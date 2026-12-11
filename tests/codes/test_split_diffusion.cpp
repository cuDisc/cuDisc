/*
    Tests of SplitDiffusion (split_diffusion.h) and ThetaSpacing::sinh, on the gas
    of isoPD.cpp (hydrostatic, vertically isothermal, gas floor at large heights),
    on the sinh and the power grid:

      1. sinh grid: the ghost cells mirror the first interior cells;
      2. a uniform mixing ratio has (to round-off) no diffusion rate;
      3. the rate agrees with that of the library's closed-boundary Diffusion
         (the flux limiter is inactive here), from one forward-Euler step;
      4. the rate conserves mass;
      5. a long step (1000 dt_explicit, sub-cycled): mass conserved, the
         mixing ratio stays within its initial range, a uniform ratio and a
         uniform velocity unchanged.
*/
#include <algorithm>
#include <cmath>
#include <iostream>

#include "advection.h"
#include "constants.h"
#include "dustdynamics.h"
#include "field.h"
#include "grid.h"
#include "hydrostatic.h"
#include "split_diffusion.h"
#include "star.h"
#include "disc_helpers.h"

int n_fail = 0 ;

void check(bool ok, const std::string& what, double value) {
    std::cout << "  " << (ok ? "pass" : "FAIL") << ": " << what << " = " << value << "\n" ;
    if (!ok) n_fail++ ;
}

void run_tests(ThetaSpacing spacing) {

    Grid::params p;
    p.NR = 100; p.Nphi = 100; p.Nghost = 2;
    p.Rmin = 5.*au; p.Rmax = 500.*au;
    p.theta_min = 0.; p.theta_max = M_PI/6.;
    p.theta_power = 0.75; p.theta_sinh_scale = 0.01;
    p.R_spacing = RadialSpacing::log;
    p.theta_spacing = spacing;
    Grid g(p);

    std::cout << (spacing == ThetaSpacing::sinh ? "sinh" : "power") << " grid:\n" ;

    int NR = g.NR+2*g.Nghost, NZ = g.Nphi+2*g.Nghost ;

    if (spacing == ThetaSpacing::sinh) {
        double err = 0 ;
        for (int n=0; n<=g.Nghost; n++)
            err = std::max(err, std::abs(g.Ze(10, g.Nghost-n) + g.Ze(10, g.Nghost+n))/g.Ze(10, g.Nghost+1)) ;
        check(err < 1e-12, "1. mirror ghosts, max |Z(-n) + Z(n)| / Z(1)", err) ;
    }

    // isoPD gas
    double alpha = 1e-3, mu = 2.4, Mdisc = 0.07*Msun, r_c = 30*au ;
    double L = 4.*M_PI*sigma_SB*std::pow(4500., 4.)*std::pow(1.7*Rsun, 2.) ;
    Star star(GMsun, L, 4500.) ;
    CudaArray<double> Sig = make_CudaArray<double>(NR) ;
    Field<double> cs2 = create_field<double>(g), cs = create_field<double>(g) ;
    Field<Prims> wg = create_field<Prims>(g) ;
    double Mtot = 0 ;
    for (int i=0; i<NR; i++) {
        Sig[i] = std::pow(g.Rc(i)/r_c, -1.) * std::exp(-g.Rc(i)/r_c) ;
        Mtot += M_PI*Sig[i]*(g.Re(i+1)*g.Re(i+1) - g.Re(i)*g.Re(i)) ;
        for (int j=0; j<NZ; j++) {
            double T = std::pow(6.25e-3 * L / (M_PI * g.Rc(i)*g.Rc(i) * sigma_SB), 0.25) ;
            cs2(i,j) = k_B*T/(mu*m_H) ;
            cs(i,j) = std::sqrt(cs2(i,j)) ;
        }
    }
    for (int i=0; i<NR; i++) Sig[i] *= Mdisc/Mtot ;
    compute_hydrostatic_equilibrium(star, g, wg, cs2, Sig, 1e-100) ;
    Field3D<double> D = create_field3D<double>(g, 1) ;
    compute_D(g, D, wg, cs2, 1., alpha, 1.) ;
    cudaDeviceSynchronize() ;

    // Test fields: 0 smooth in (ln R, z/R), 1 a uniform mixing ratio
    const int Nd = 2 ;
    double floor = 1e-12 ;
    SplitDiffusion diff(g, Nd, floor, 1e-100) ;
    diff.update_coefficients(g, wg, D) ;
    double dt_FE = diff.get_explicit_limit() ;
    std::cout << "  explicit limit " << dt_FE/year << " yr\n" ;

    Field3D<double> u = create_field3D<double>(g, Nd), r = create_field3D<double>(g, Nd) ;
    auto c_init = [&](int i, int j) {
        double x = std::log(g.Rc(i)/g.Rc(g.Nghost))/std::log(g.Rc(NR-g.Nghost-1)/g.Rc(g.Nghost)) ;
        double y = g.Zc(i,j)/g.Rc(i)/0.05 ;
        return 1 + 0.5*std::sin(6*x)*std::cos(3*y) ;
    } ;
    for (int i=0; i<NR; i++)
        for (int j=0; j<NZ; j++) {
            u(i,j,0) = wg(i,j).rho * c_init(i,j) ;
            u(i,j,1) = 0.01*wg(i,j).rho ;
        }
    diff.rate(g, wg, cs, u, r) ;
    cudaDeviceSynchronize() ;

    // 2. Uniform mixing ratio
    double r_unif = 0 ;
    for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
        for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++)
            r_unif = std::max(r_unif, std::abs(r(i,j,1))*dt_FE/u(i,j,1)) ;
    check(r_unif < 1e-14, "2. uniform ratio, max |rate| dt_explicit / rho", r_unif) ;

    // 3. Against the library: one forward-Euler step is exactly rho + dt * rate
    {
        Field<double> rho_g = create_field<double>(g), nu = create_field<double>(g) ;
        Field3D<double> v = create_field3D<double>(g, 1) ;
        for (int i=0; i<NR; i++)
            for (int j=0; j<NZ; j++) {
                rho_g(i,j) = wg(i,j).rho ; nu(i,j) = D(i,j,0)/wg(i,j).rho ; v(i,j,0) = u(i,j,0) ;
            }
        double dt = 0.5*dt_FE ;
        Diffusion lib ;
        lib(g, v, rho_g, nu, dt) ;
        cudaDeviceSynchronize() ;
        double err = 0, scale = 0 ;
        for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
            for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
                err = std::max(err, std::abs((v(i,j,0) - u(i,j,0))/dt - r(i,j,0))*dt/u(i,j,0)) ;
                scale = std::max(scale, std::abs(r(i,j,0))*dt/u(i,j,0)) ;
            }
        // The flux limiter is inactive for this smooth field
        check(err < 1e-10*scale, "3. max |rate - library Diffusion| / max |rate|", err/scale) ;
    }

    // 4. Mass conservation of the rate
    {
        double s = 0, a = 0 ;
        for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
            for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
                s += r(i,j,0)*g.volume(i,j) ; a += std::abs(r(i,j,0))*g.volume(i,j) ;
            }
        check(std::abs(s) < 1e-14*a, "4. |sum V rate| / sum V |rate|", std::abs(s)/a) ;
    }

    // 5. A long step
    {
        Field3D<Prims> wd = create_field3D<Prims>(g, Nd) ;
        double M0 = 0, M1 = 0 ;
        for (int i=0; i<NR; i++)
            for (int j=0; j<NZ; j++)
                for (int k=0; k<Nd; k++) {
                    wd(i,j,k) = {u(i,j,k), 1., 1., 1.} ;
                    if (k == 0 && i >= g.Nghost && i < g.NR+g.Nghost && j >= g.Nghost && j < g.Nphi+g.Nghost)
                        M0 += u(i,j,0)*g.volume(i,j) ;
                }
        int stages = diff(g, wd, wg, D, cs, 1000*dt_FE) ;
        cudaDeviceSynchronize() ;
        double cmin = 1e300, cmax = -1e300, dev = 0, vdev = 0 ;
        for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
            for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
                double c = wd(i,j,0).rho/wg(i,j).rho ;
                cmin = std::min(cmin, c) ; cmax = std::max(cmax, c) ;
                M1 += wd(i,j,0).rho*g.volume(i,j) ;
                dev = std::max(dev, std::abs(wd(i,j,1).rho/(0.01*wg(i,j).rho) - 1)) ;
                for (int k=0; k<Nd; k++)
                    vdev = std::max({vdev, std::abs(wd(i,j,k).v_R - 1), std::abs(wd(i,j,k).v_Z - 1)}) ;
            }
        std::cout << "  1000 dt_explicit in " << stages << " RKL2 stages\n" ;
        check(std::abs(M1/M0 - 1) < 1e-13, "5. mass change / mass", M1/M0 - 1) ;
        check(cmin > 0.5 - 1e-12 && cmax < 1.5 + 1e-12, "5. min mixing ratio (initial 0.5 to 1.5)", cmin) ;
        check(cmin > 0.5 - 1e-12 && cmax < 1.5 + 1e-12, "5. max mixing ratio (initial 0.5 to 1.5)", cmax) ;
        check(dev < 1e-12, "5. uniform ratio, max |c/c0 - 1|", dev) ;
        check(vdev < 1e-13, "5. uniform velocity (v_R, v_Z), max |v - v0| / v0", vdev) ;
        check(diff.added_mass() == 0, "5. mass added by the positivity floor", diff.added_mass()) ;
    }
}

int main() {
    run_tests(ThetaSpacing::sinh) ;
    run_tests(ThetaSpacing::power) ;

    if (n_fail)
        std::cout << n_fail << " checks FAILED\n" ;
    else
        std::cout << "All checks passed\n" ;
    return n_fail > 0 ;
}
