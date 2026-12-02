/* Unit test of the transport and coagulation of several ice/vapour species.
 *
 * The ice of each species is a tracer of the dust and the vapours move with
 * the gas, so splitting a species into two identical species of half the
 * abundance must give half its ice and vapour for each, and leave the dust
 * unchanged. This is checked for the 2D dust transport (DustDynamics) and
 * the coagulation of the ice tracers (integrate_tracers).
 */
#include <iostream>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>

#include "dustdynamics.h"
#include "sources.h"
#include "cuda_array.h"
#include "grid.h"
#include "field.h"
#include "constants.h"
#include "gas1d.h"
#include "hydrostatic.h"
#include "icevapour.h"
#include "coagulation/coagulation.h"
#include "coagulation/integration.h"

static const int n_spec = 20 ;
static const double rho_p = 1.6, rho_ice = 1. ;
static const double floor_d = 1e-10, gas_floor = 1e-100 ;
static const double mu = 2.4, M_star = 1., alpha = 1e-3 ;

void set_up_gas(Grid& g, CudaArray<double>& Sig_g, CudaArray<double>& nu, Field<double>& T, Field<double>& cs, Field<double>& cs2, Star& star) {

    double r_c = 30*au;
    double Mtot = 0.;
    double Mdisc = 0.07*Msun;

    for (int i=0; i<g.NR+2*g.Nghost; i++) {

        Sig_g[i] =  std::pow(g.Rc(i)/r_c, -1.) * std::exp(-g.Rc(i)/r_c);
        Mtot += M_PI*Sig_g[i]*(g.Re(i+1)*g.Re(i+1) - g.Re(i)*g.Re(i));
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            T(i,j) = std::pow(6.25e-3 * star.L / (M_PI * g.Rc(i)*g.Rc(i) * sigma_SB), 0.25);
            cs(i,j) = std::sqrt(k_B*T(i,j) / (mu*m_H));
            cs2(i,j) = k_B*T(i,j) / (mu*m_H);
            nu[i] = alpha * cs(i,j) * cs(i,j) / std::sqrt(star.GM/std::pow(g.Rc(i), 3.));
        }
    }

    for (int i=0; i<g.NR+2*g.Nghost; i++) {
        Sig_g[i] *= Mdisc/Mtot + 1e-30;
    }
}

void set_up_dust(Grid& g, Field3D<Prims>& qd, Field<Prims>& wg, Field3D<double>& D, SizeGrid& sizes, Field<double>& cs) {

    double d_to_g = 0.01;

    for (int i=0; i<g.NR+2*g.Nghost; i++) {
        double vk = std::sqrt(GMsun*M_star/g.Rc(i));
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            double rho_tot = 0;
            for (int k=0; k<qd.Nd; k++) {
                qd(i,j,k).rho = std::pow(sizes.grain_props(i,j,k).a/sizes.grain_props(i,j,0).a, 0.5) * std::exp(-std::pow(sizes.grain_props(i,j,k).a/0.1, 10.));
                D(i,j,k) = wg(i,j).rho * (alpha * cs(i,j) * cs(i,j) / std::sqrt(GMsun/std::pow(g.Rc(i), 3.))) ;
                rho_tot += qd(i,j,k).rho;
            }
            for (int k=0; k<qd.Nd; k++) {
                qd(i,j,k).rho = std::max(qd(i,j,k).rho * d_to_g*wg(i,j).rho/rho_tot, 0.1*floor_d*wg(i,j).rho);
                qd(i,j,k).v_R   = 0.;
                qd(i,j,k).v_phi = vk;
                qd(i,j,k).v_Z   = 0.;
            }
        }
    }
}

// A species with abundance X: the vapour varies with radius, and the ice is
// a fraction of the dust that also varies with radius and size.
void set_molecule(Grid& g, Field<Prims>& wg, Field3D<Prims>& wd, Molecules& mol, int s, double X) {
    for (int i=0; i<g.NR+2*g.Nghost; i++) {
        double x = (i + 0.5) / (g.NR+2*g.Nghost) ;
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            mol.vap(i,j,s) = X * x * wg(i,j).rho + 1e-100*floor_d*wg(i,j).rho ;
            for (int k=0; k<wd.Nd; k++)
                mol.ice(i,j,s,k) = X * 50 * (1 - x) * (k + 1.) / wd.Nd * wd(i,j,k).rho + 1e-100*floor_d*wg(i,j).rho ;
        }
    }
}

struct Result {
    Field<Prims> Wg ;
    Field3D<Prims> Wd ;
    Molecules mol ;
} ;

// Transport for a fixed number of steps then coagulation, for the species
// split into the given abundances
Result run(Grid& g, Star& star, std::vector<double> X) {

    SizeGridIce sizes(g, 1e-5, 10., n_spec, rho_p, rho_ice) ;

    Field3D<Prims> Ws_d = create_field3D<Prims>(g, n_spec);
    Field<Prims> Ws_g = create_field<Prims>(g);
    CudaArray<double> Sig_g = make_CudaArray<double>(g.NR+2*g.Nghost);
    CudaArray<double> nu = make_CudaArray<double>(g.NR+2*g.Nghost);
    Field<double> T = create_field<double>(g);
    Field<double> cs = create_field<double>(g);
    Field<double> cs2 = create_field<double>(g);
    Field<double> alpha2D = create_field<double>(g);
    Field<double> mu2D = create_field<double>(g);
    Field3D<double> D = create_field3D<double>(g, n_spec);

    set_up_gas(g, Sig_g, nu, T, cs, cs2, star);

    int gas_boundary = BoundaryFlags::open_R_inner | BoundaryFlags::open_R_outer | BoundaryFlags::open_Z_outer;
    compute_hydrostatic_equilibrium(star, g, Ws_g, cs2, Sig_g, gas_floor);
    calc_gas_velocities(g, Sig_g, Ws_g, cs2, nu, alpha, star, gas_boundary, gas_floor);
    for (int i=0; i<g.NR + 2*g.Nghost; i++) {
        for (int j=0; j<g.Nphi + 2*g.Nghost; j++) {
            alpha2D(i,j) = alpha;
            mu2D(i,j) = mu;
        }
    }
    set_up_dust(g, Ws_d, Ws_g, D, sizes, cs);

    std::vector<IceSpecies> species(X.size(), IceSpecies{28*m_H, 850.}) ;
    Molecules mol(g, species, n_spec) ;
    for (int s=0; s<(int)X.size(); s++)
        set_molecule(g, Ws_g, Ws_d, mol, s, X[s]) ;
    sizes.update_sizes(Ws_g, Ws_d, mol.ice) ;

    // Transport

    Sources src(T, Ws_g, sizes, floor_d, M_star, mu2D);
    DustDynamics dyn(D, cs, src, 0.4, 0.2, floor_d, gas_floor);
    dyn.set_boundaries(BoundaryFlags::open_R_inner | BoundaryFlags::open_R_outer | BoundaryFlags::open_Z_outer);

    for (int n=0; n<50; n++) {
        double dt = dyn.get_CFL_limit(g, Ws_d, Ws_g, mol) ;
        dyn(g, Ws_d, Ws_g, dt, mol, sizes) ;
    }

    // Coagulation

    BirnstielKernel kernel = BirnstielKernel(g, sizes, Ws_d, Ws_g, cs, alpha2D, mu2D, M_star);
    kernel.set_fragmentation_threshold(100.);
    BS32Integration<CoagulationRate<decltype(kernel), SimpleErosion>>
        coag(create_coagulation_rate(sizes, kernel, SimpleErosion(1,11/6.,sizes.min_mass())), 1e-2, 1e-10) ;

    double dt_coag = 0;
    std::cout.setstate(std::ios_base::failbit);
    coag.integrate_tracers(g, Ws_d, Ws_g, mol, sizes, 100*year, dt_coag, floor_d) ;
    std::cout.clear();
    (void) cudaDeviceSynchronize() ;

    return Result{std::move(Ws_g), std::move(Ws_d), std::move(mol)} ;
}

int main() {

    std::cout << "Test multi-species ice/vapour transport and coagulation... ";
    std::cout.flush() ;

    Grid::params p;
    p.NR = 20;
    p.Nphi = 40;
    p.Nghost = 2;
    p.Rmin = 1.*au;
    p.Rmax = 5.*au;
    p.theta_min = 0. ;
    p.theta_power = 0.75;
    p.theta_max = M_PI/6.;
    p.R_spacing = RadialSpacing::log ;
    p.theta_spacing = ThetaSpacing::power;

    Grid g(p);

    double T_star=4500., R_star = 1.7*Rsun;
    double L_star = 4.*M_PI*sigma_SB*std::pow(T_star, 4.)*std::pow(R_star, 2.);
    Star star(GMsun*M_star, L_star, T_star);

    double X = 1e-4 ;
    Result one = run(g, star, {X}) ;
    Result two = run(g, star, {0.5*X, 0.5*X}) ;

    // Relative differences of the dust, and of half the single species' ice /
    // vapour and each of the split species. Each species has its own floor
    // (the vapour floor is floor*rho_gas), which the split run therefore
    // carries twice: the near-empty cells above the disc, where the vapour is
    // floored, are not compared, nor are ice densities near their floor.
    auto rel = [](double x, double y, double scale) { return std::abs(x-y) / (std::abs(x) + std::abs(y) + scale) ; } ;
    double err_d = 0, err_mol = 0 ;
    for (int i=g.Nghost; i<g.NR+g.Nghost; i++) {
        for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
            for (int k=0; k<n_spec; k++)
                err_d = std::max(err_d, rel(one.Wd(i,j,k).rho, two.Wd(i,j,k).rho, 1e-30)) ;
            if (one.Wg(i,j).rho < 1e-30) continue ;
            double scale = 1e-30*one.Wg(i,j).rho ;
            for (int s=0; s<2; s++) {
                err_mol = std::max(err_mol, rel(0.5*one.mol.vap(i,j,0), two.mol.vap(i,j,s), scale)) ;
                for (int k=0; k<n_spec; k++)
                    err_mol = std::max(err_mol, rel(0.5*one.mol.ice(i,j,0,k), two.mol.ice(i,j,s,k), scale)) ;
            }
        }
    }

    // The coagulation rates use atomics, so the order of the sums (and hence
    // the round-off) can differ between the two runs
    double tol = 1e-10 ;
    if (err_d < tol && err_mol < tol) {
        printf("Pass.\n");
    }
    else {
        printf("\n\tdust error = %g, ice/vapour error = %g, fail.\n", err_d, err_mol);
    }
    return 0;
}
