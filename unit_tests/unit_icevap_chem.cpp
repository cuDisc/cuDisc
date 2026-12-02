/* Unit test of the multi-species ice/vapour chemistry (IceVapChem).
 *
 * On a small patch of disc with a range of temperatures, checks that:
 *  1. for a single species the shared and independent mantle models agree
 *     exactly;
 *  2. with a shared mantle, splitting a species into two identical species of
 *     half the abundance gives half the vapour and ice of each;
 *  3. with CO and H2O, the mass of each species is conserved in each cell, CO
 *     stays in the vapour and H2O freezes out in the warmest cell, and the
 *     mean molecular weight includes both vapours;
 *  4. the vertically integrated (1D) chemistry, IceVapChem1D, conserves the
 *     mass of each species, and 2 holds for it too;
 *  5. the opacities with a separate optical component for each ice species
 *     agree with those for all ice as one component when the components are
 *     the same, and differ when they are not.
 */
#include <iostream>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#include "cuda_array.h"
#include "grid.h"
#include "field.h"
#include "constants.h"
#include "bins.h"
#include "dustdynamics.h"
#include "icevapour.h"
#include "cuzzi_opacs.h"

static const int n_spec = 20 ;           // Grain sizes
static const double rho_p = 1.6, rho_ice = 1. ;
static const double floor_d = 1e-10 ;    // Dust floor (relative to the gas)
static const double mu_HHe = 2.34 ;

static const IceSpecies CO  = {28*m_H, 850.} ;
static const IceSpecies H2O = {18*m_H, 5770.} ;

// Wavelength grid in micron (only the UV bands matter, and J = 0 here)
static std::vector<double> make_wle() {
    std::vector<double> wle(40) ;
    for (int l=0; l<40; l++)
        wle[l] = 0.05 * std::pow(1000./0.05, l/39.) ;
    return wle ;
}

// Gas, temperature and radiation field of the test patch
struct Disc {
    Grid& g ;
    Field<Prims> Wg ;
    Field<double> T, F_UV, mu ;
    Field3D<double> J ;
    CudaArray<double> h_phdiss ;
    std::vector<double> wle ;
    WavelengthBinner bins ;

    Disc(Grid& g_, int n_bands)
      : g(g_), Wg(create_field<Prims>(g_)), T(create_field<double>(g_)), F_UV(create_field<double>(g_)), mu(create_field<double>(g_)),
        J(create_field3D<double>(g_, n_bands)), h_phdiss(make_CudaArray<double>(g_.NR+2*g_.Nghost)),
        wle(make_wle()), bins((int)wle.size(), wle, n_bands)
    {
        int NR = g.NR+2*g.Nghost, NZ = g.Nphi+2*g.Nghost ;
        for (int i=0; i<NR; i++) {
            h_phdiss[i] = 1e100 ; // No photodissociation
            for (int j=0; j<NZ; j++) {
                Wg(i,j).rho = 1e-12 * (1 + 0.1*i - 0.05*j) ;
                Wg(i,j).v_R = Wg(i,j).v_Z = 0 ;
                Wg(i,j).v_phi = 3e5 ;
                T(i,j) = 18. + 22. * (i*NZ + j) / (NR*NZ - 1.) ;  // 18 - 40 K
                F_UV(i,j) = 0 ;
                mu(i,j) = mu_HHe ;
                for (int l=0; l<J.Nd; l++) J(i,j,l) = 0 ;
            }
        }
    }
} ;

// MRN-like dust, 1% of the gas
static void set_dust(Grid& g, Field<Prims>& Wg, SizeGrid& sizes, Field3D<Prims>& Wd) {
    for (int i=0; i<g.NR+2*g.Nghost; i++) {
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            double tot = 0 ;
            for (int k=0; k<Wd.Nd; k++) {
                Wd(i,j,k).rho = std::pow(sizes.grain_props(i,j,k).a/sizes.grain_props(i,j,0).a, 0.5) ;
                tot += Wd(i,j,k).rho ;
            }
            for (int k=0; k<Wd.Nd; k++) {
                Wd(i,j,k).rho *= 0.01*Wg(i,j).rho/tot ;
                Wd(i,j,k).v_R = Wd(i,j,k).v_Z = 0 ;
                Wd(i,j,k).v_phi = Wg(i,j).v_phi ;
            }
        }
    }
}

// Species s starts with abundance X (by mass), 1/4 of it as ice spread over
// the sizes in proportion to the dust mass.
static void set_molecule(Grid& g, Field<Prims>& Wg, Field3D<Prims>& Wd, Molecules& mol, int s, double X) {
    for (int i=0; i<g.NR+2*g.Nghost; i++) {
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            double rho_d = 0 ;
            for (int k=0; k<Wd.Nd; k++) rho_d += Wd(i,j,k).rho ;

            mol.vap(i,j,s) = 0.75 * X * Wg(i,j).rho ;
            for (int k=0; k<Wd.Nd; k++)
                mol.ice(i,j,s,k) = 0.25 * X * Wg(i,j).rho * Wd(i,j,k).rho / rho_d ;
        }
    }
}

// Run the chemistry for a while
static void evolve(Disc& d, Molecules& mol, MantleModel mantle) {

    SizeGridIce sizes(d.g, 1e-5, 0.1, n_spec, rho_p, rho_ice) ;
    Field3D<Prims> Wd = create_field3D<Prims>(d.g, n_spec) ;
    set_dust(d.g, d.Wg, sizes, Wd) ;
    sizes.update_sizes(d.Wg, Wd, mol.ice) ;

    IceVapChem chem(d.g, d.T, d.bins, d.J, Wd, d.Wg, sizes, mol, d.h_phdiss, d.F_UV, d.mu, mu_HHe, floor_d) ;
    chem.set_mantle_model(mantle) ;

    double dt = 1e-3*year, dt_chem ;
    for (int n=0; n<25; n++) {
        chem.imp_update(dt, dt_chem) ;
        dt *= 2 ;
    }
    (void) cudaDeviceSynchronize() ;
}

// The same with IceVapChem1D, using surface densities Sigma = rho * H_col
static const double H_col = 1e14 ;

static void evolve1D(Disc& d, Molecules& mol, MantleModel mantle) {

    SizeGridIce sizes(d.g, 1e-5, 0.1, n_spec, rho_p, rho_ice) ;
    Field3D<Prims> Wd = create_field3D<Prims>(d.g, n_spec) ;
    set_dust(d.g, d.Wg, sizes, Wd) ;

    Field3D<Prims1D> Wd1 = create_field3D<Prims1D>(d.g, n_spec) ;
    Field<Prims1D> Wg1 = create_field<Prims1D>(d.g) ;
    for (int i=0; i<d.g.NR+2*d.g.Nghost; i++) 
        for (int j=0; j<d.g.Nphi+2*d.g.Nghost; j++) {
            Wg1(i,j) = Prims1D{d.Wg(i,j).rho*H_col, 0., d.Wg(i,j).v_phi} ;
            for (int k=0; k<n_spec; k++)
                Wd1(i,j,k) = Prims1D{Wd(i,j,k).rho*H_col, 0., Wd(i,j,k).v_phi} ;
        }
    sizes.update_sizes(Wg1, Wd1, mol.ice) ;

    IceVapChem1D chem(d.g, d.T, Wd1, Wg1, sizes, mol, mu_HHe, 1e-3, GMsun, floor_d) ;
    chem.set_mantle_model(mantle) ;

    double dt = 1e-3*year, dt_chem ;
    for (int n=0; n<25; n++) {
        chem.imp_update(dt, dt_chem) ;
        dt *= 2 ;
    }
    (void) cudaDeviceSynchronize() ;
}

static Molecules new_molecules(Disc& d, std::vector<IceSpecies> species, std::vector<double> X) {
    Molecules mol(d.g, species, n_spec) ;
    Field3D<Prims> Wd = create_field3D<Prims>(d.g, n_spec) ;
    SizeGrid sizes(d.g, 1e-5, 0.1, n_spec, rho_p) ;
    set_dust(d.g, d.Wg, sizes, Wd) ;
    for (int s=0; s<(int)species.size(); s++)
        set_molecule(d.g, d.Wg, Wd, mol, s, X[s]) ;
    return mol ;
}

// Largest relative difference between a*vap/ice of species sa of A and the
// vapour/ice of species sb of B over the interior cells
static double max_rel_diff(Grid& g, Molecules& A, int sa, double a, Molecules& B, int sb) {
    double err = 0 ;
    auto rel = [](double x, double y) { return std::abs(x-y) / (std::abs(x) + std::abs(y) + 1e-300) ; } ;
    for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
        for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
            err = std::max(err, rel(a*A.vap(i,j,sa), B.vap(i,j,sb))) ;
            for (int k=0; k<n_spec; k++)
                err = std::max(err, rel(a*A.ice(i,j,sa,k), B.ice(i,j,sb,k))) ;
        }
    return err ;
}

static double total(Molecules& mol, int i, int j, int s) {
    double tot = mol.vap(i,j,s) ;
    for (int k=0; k<n_spec; k++) tot += mol.ice(i,j,s,k) ;
    return tot ;
}

int main() {

    std::cout << "Test multi-species ice/vapour chemistry... ";
    std::cout.flush() ;

    Grid::params p;
    p.NR = 6;
    p.Nphi = 6;
    p.Nghost = 2;
    p.Rmin = 10.*au;
    p.Rmax = 12.*au;
    p.theta_min = 0. ;
    p.theta_power = 0.75;
    p.theta_max = 0.1;
    p.R_spacing = RadialSpacing::log ;
    p.theta_spacing = ThetaSpacing::power;

    Grid g(p);
    Disc d(g, 4) ;

    std::vector<std::string> failures ;
    auto check = [&](bool ok, std::string what) { if (!ok) failures.push_back(what) ; } ;

    double X_CO = 1e-4, X_H2O = 3e-4 ;

    // 1. One species: the mantle models agree
    {
        Molecules ind = new_molecules(d, {CO}, {X_CO}) ;
        Molecules sha = new_molecules(d, {CO}, {X_CO}) ;
        evolve(d, ind, MantleModel::independent) ;
        evolve(d, sha, MantleModel::shared) ;
        double err = max_rel_diff(g, ind, 0, 1., sha, 0) ;
        check(err == 0, "single species: shared and independent mantles differ by " + std::to_string(err)) ;
    }

    // 2. Shared mantle: two half species behave as one
    {
        Molecules one = new_molecules(d, {CO}, {X_CO}) ;
        Molecules two = new_molecules(d, {CO, CO}, {0.5*X_CO, 0.5*X_CO}) ;
        evolve(d, one, MantleModel::shared) ;
        evolve(d, two, MantleModel::shared) ;
        double err = std::max(max_rel_diff(g, one, 0, 0.5, two, 0), max_rel_diff(g, one, 0, 0.5, two, 1)) ;
        check(err < 1e-12, "shared mantle: split species differ by " + std::to_string(err)) ;

        // Independent mantles each have half the layers, so where the ice is
        // more than a monolayer thick the split changes the desorption: this
        // checks that the test reaches that regime
        Molecules ind = new_molecules(d, {CO, CO}, {0.5*X_CO, 0.5*X_CO}) ;
        evolve(d, ind, MantleModel::independent) ;
        err = max_rel_diff(g, one, 0, 0.5, ind, 0) ;
        check(err > 1e-3, "independent mantles: split species only differ by " + std::to_string(err) + " (no multilayer ice?)") ;
    }

    // 3. CO and H2O
    for (MantleModel mantle : {MantleModel::independent, MantleModel::shared}) {
        std::string name = mantle == MantleModel::shared ? "shared" : "independent" ;

        Molecules mol = new_molecules(d, {CO, H2O}, {X_CO, X_H2O}) ;

        Field3D<double> tot0 = create_field3D<double>(g, 2) ;
        for (int i=0; i<g.NR+2*g.Nghost; i++)
            for (int j=0; j<g.Nphi+2*g.Nghost; j++)
                for (int s=0; s<2; s++)
                    tot0(i,j,s) = total(mol, i, j, s) ;

        evolve(d, mol, mantle) ;

        double err = 0 ;
        for (int i=g.Nghost; i<g.NR+g.Nghost; i++)
            for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++)
                for (int s=0; s<2; s++)
                    err = std::max(err, std::abs(total(mol,i,j,s) - tot0(i,j,s)) / tot0(i,j,s)) ;
        check(err < 1e-12, name + ": mass not conserved, error " + std::to_string(err)) ;

        // Warmest cell (40 K): CO in the vapour, H2O frozen out
        int i = g.NR+g.Nghost-1, j = g.Nphi+g.Nghost-1 ;
        double f_CO = mol.vap(i,j,0) / total(mol,i,j,0) ;
        double f_H2O = mol.vap(i,j,1) / total(mol,i,j,1) ;
        check(f_CO > 0.99, name + ": CO vapour fraction at 40 K is " + std::to_string(f_CO)) ;
        check(f_H2O < 0.01, name + ": H2O vapour fraction at 40 K is " + std::to_string(f_H2O)) ;

        // Mean molecular weight from both vapours
        double rho_g = d.Wg(i,j).rho, rho_v = mol.vap(i,j,0) + mol.vap(i,j,1) ;
        double f0 = mol.vap(i,j,0)/(rho_g + rho_v), f1 = mol.vap(i,j,1)/(rho_g + rho_v) ;
        double mu = 1./(f0/28. + f1/18. + (1-f0-f1)/mu_HHe) ;
        check(std::abs(d.mu(i,j) - mu) < 1e-12*mu, name + ": mean molecular weight " + std::to_string(d.mu(i,j)) + " != " + std::to_string(mu)) ;
    }

    // 4. 1D chemistry
    {
        auto to_Sigma = [&](Molecules& mol) {
            for (int i=0; i<g.NR+2*g.Nghost; i++) 
                for (int j=0; j<g.Nphi+2*g.Nghost; j++) 
                    for (int s=0; s<mol.num_species(); s++) {
                        mol.vap(i,j,s) *= H_col ;
                        for (int k=0; k<n_spec; k++) mol.ice(i,j,s,k) *= H_col ;
                    }
        } ;

        Molecules mol = new_molecules(d, {CO, H2O}, {X_CO, X_H2O}) ;
        to_Sigma(mol) ;
        Field3D<double> tot0 = create_field3D<double>(g, 2) ;
        for (int i=0; i<g.NR+2*g.Nghost; i++) 
            for (int j=0; j<g.Nphi+2*g.Nghost; j++) 
                for (int s=0; s<2; s++)
                    tot0(i,j,s) = total(mol, i, j, s) ;

        evolve1D(d, mol, MantleModel::shared) ;

        double err = 0, f_H2O = 0 ;
        for (int i=g.Nghost; i<g.NR+g.Nghost; i++) 
            for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
                for (int s=0; s<2; s++)
                    err = std::max(err, std::abs(total(mol,i,j,s) - tot0(i,j,s)) / tot0(i,j,s)) ;
                f_H2O = std::max(f_H2O, mol.vap(i,j,1) / total(mol,i,j,1)) ;
            }
        check(err < 1e-12, "1D: mass not conserved, error " + std::to_string(err)) ;
        check(f_H2O < 0.01, "1D: H2O vapour fraction " + std::to_string(f_H2O)) ;

        Molecules one = new_molecules(d, {CO}, {X_CO}) ;
        Molecules two = new_molecules(d, {CO, CO}, {0.5*X_CO, 0.5*X_CO}) ;
        to_Sigma(one) ;
        to_Sigma(two) ;
        evolve1D(d, one, MantleModel::shared) ;
        evolve1D(d, two, MantleModel::shared) ;
        err = std::max(max_rel_diff(g, one, 0, 0.5, two, 0), max_rel_diff(g, one, 0, 0.5, two, 1)) ;
        check(err < 1e-12, "1D shared mantle: split species differ by " + std::to_string(err)) ;
    }

    // 5. Opacities
    {
        std::cout.setstate(std::ios_base::failbit);
        CuzziOpacs<DSHARPwCOComp> opacs(n_spec, 50, 1e-1, 1e5) ;
        std::cout.clear();

        SizeGridIce sizes(g, 1e-5, 0.1, n_spec, rho_p, rho_ice) ;
        Field3D<Prims> Wd = create_field3D<Prims>(g, n_spec) ;
        set_dust(g, d.Wg, sizes, Wd) ;
        Field<double> rho_tot = create_field<double>(g) ;
        Field3D<double> kabs_1 = create_field3D<double>(g, opacs.n_lam), ksca_1 = create_field3D<double>(g, opacs.n_lam) ;
        Field3D<double> kabs_2 = create_field3D<double>(g, opacs.n_lam), ksca_2 = create_field3D<double>(g, opacs.n_lam) ;

        auto max_diff = [&]() {
            (void) cudaDeviceSynchronize() ;
            double err = 0 ;
            for (int i=g.Nghost; i<g.NR+g.Nghost; i++) 
                for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) 
                    for (int l=0; l<opacs.n_lam; l++) {
                        err = std::max(err, std::abs(kabs_1(i,j,l) - kabs_2(i,j,l)) / (kabs_1(i,j,l) + kabs_2(i,j,l))) ;
                        err = std::max(err, std::abs(ksca_1(i,j,l) - ksca_2(i,j,l)) / (ksca_1(i,j,l) + ksca_2(i,j,l))) ;
                    }
            return err ;
        } ;

        // Ice-rich grains (about 15% ice by mass)
        double X_ice = 4e-3 ;

        // Two species with the same optical constants as the last component (CO)
        Molecules same = new_molecules(d, {CO, CO}, {X_ice, X_ice}) ;
        sizes.update_sizes(d.Wg, Wd, same.ice) ;
        calculate_total_rhokappa(g, sizes, Wd, d.Wg, rho_tot, opacs, kabs_1, ksca_1, same) ;
        opacs.set_ice_components({&opacs.comp.CO, &opacs.comp.CO}) ;
        calculate_total_rhokappa(g, sizes, Wd, d.Wg, rho_tot, opacs, kabs_2, ksca_2, same) ;
        double err = max_diff() ;
        check(err < 1e-12, "opacities: identical ice components differ from one component by " + std::to_string(err)) ;

        // CO and water ice
        Molecules mixed = new_molecules(d, {CO, H2O}, {X_ice, X_ice}) ;
        sizes.update_sizes(d.Wg, Wd, mixed.ice) ;
        opacs.set_ice_components({}) ;
        calculate_total_rhokappa(g, sizes, Wd, d.Wg, rho_tot, opacs, kabs_1, ksca_1, mixed) ;
        opacs.set_ice_components({&opacs.comp.CO, &opacs.comp.ice}) ;
        calculate_total_rhokappa(g, sizes, Wd, d.Wg, rho_tot, opacs, kabs_2, ksca_2, mixed) ;
        err = max_diff() ;
        check(err > 1e-3, "opacities: CO and water ice components only differ from one component by " + std::to_string(err)) ;

        // One component for two species
        opacs.set_ice_components({&opacs.comp.CO}) ;
        bool thrown = false ;
        try {
            calculate_total_rhokappa(g, sizes, Wd, d.Wg, rho_tot, opacs, kabs_2, ksca_2, mixed) ;
        }
        catch (std::invalid_argument&) {
            thrown = true ;
        }
        check(thrown, "opacities: no error for the wrong number of ice components") ;
    }

    if (failures.empty()) {
        printf("Pass.\n");
    }
    else {
        printf("fail:\n");
        for (auto& f : failures) printf("\t%s\n", f.c_str());
    }
    return 0;
}
