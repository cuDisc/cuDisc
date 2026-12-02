#ifndef _CUDISC_ICEVAPOUR_H
#define _CUDISC_ICEVAPOUR_H

#include <filesystem>
#include <sstream>
#include <string>
#include <vector>

#include "field.h"
#include "bins.h"
#include "dustdynamics1D.h"
#include "coagulation/size_grid.h"

struct Prims;
struct Quants;

// Maximum number of ice/vapour species. The per-species parameters are passed
// to the kernels by value, so this sets the size of those arguments.
constexpr int MAX_ICE_SPECIES = 8 ;

/* struct IceDensities
 *
 * Bulk densities of the ices. A single value is used for every species.
 */
struct IceDensities {
    int n = 0 ;
    RealType rho[MAX_ICE_SPECIES] ;

    __host__ __device__
    RealType operator[](int s) const { return n == 1 ? rho[0] : rho[s] ; }

    // Whether there is a density for each of num_species species
    bool valid_for(int num_species) const { return n == 1 || n == num_species ; }
} ;

// Size grid whose grains carry an ice mantle: grain size/density are
// recomputed from the refractory and ice densities (see icevapour.cu). With
// several ice species the ice volumes add.
class SizeGridIce : public SizeGrid {

    private:

        IceDensities _rho_m_ice ;

        void set_ice_densities(const std::vector<RealType>& rho_m_ice) ;

        // Shared by all _update_sizes overrides: the size update does not
        // depend on the gas state.
        void launch_update_sizegrid(DensityView rho_dust, DensityView rho_ice) ;

    protected:

        void _update_sizes(const Field<Prims>& Wg, DensityView rho_dust, DensityView rho_ice) override ;
        void _update_sizes(const Field<Prims1D>& Wg, DensityView rho_dust, DensityView rho_ice) override ;

    public:

        // One ice density for all species
        SizeGridIce(Grid& g, RealType a_min, RealType a_max, int Nbins, RealType rho_daux, RealType rho_m_ice) :
            SizeGridIce(g, a_min, a_max, Nbins, rho_daux, std::vector<RealType>{rho_m_ice}) {}

        SizeGridIce(Grid& g, CudaArray<RealType>& a, int Nbins, RealType rho_daux, RealType rho_m_ice) :
            SizeGridIce(g, a, Nbins, rho_daux, std::vector<RealType>{rho_m_ice}) {}

        // One ice density per species (in the order of the Molecules)
        SizeGridIce(Grid& g, RealType a_min, RealType a_max, int Nbins, RealType rho_daux, const std::vector<RealType>& rho_m_ice) :
            SizeGrid(g, a_min, a_max, Nbins, rho_daux) {
            set_ice_densities(rho_m_ice) ;
        }

        SizeGridIce(Grid& g, CudaArray<RealType>& a, int Nbins, RealType rho_daux, const std::vector<RealType>& rho_m_ice) :
            SizeGrid(g, a, Nbins, rho_daux) {
            set_ice_densities(rho_m_ice) ;
        }

        RealType ice_density(int s=0) const {
            return _rho_m_ice[s];
        }

        const IceDensities& ice_densities() const {
            return _rho_m_ice ;
        }

} ;

/* struct IceSpecies
 *
 * Parameters of one ice/vapour species.
 */
struct IceSpecies {
    double m_mol ;              // Molecular mass (g)
    double T_bind ;             // Binding energy (K)
    double Y_pd = 2.7e-3 ;      // Photodesorption yield (molecules per photon)
    double L_latent = 0. ;      // Latent heat (erg/g), see IceVapChem::add_latent_heating
} ;

/* class Molecules
 *
 * Vapour and ice densities of a (small) set of species:
 *   vap(i,j,s)    : vapour density of species s
 *   ice(i,j,s,k)  : density of the ice of species s on grains of size bin k
 * ice.flat() holds the species one after another in each cell (entry
 * s*num_dust() + k), which is the layout the coagulation tracers use.
 *
 * Each species writes its own output files, mol_<name>_<n>.dat; a single
 * species without a name writes mol_<n>.dat (see file_base).
 */
class Molecules {

    private:

        Grid& _g;
        int _ndust;
        std::vector<IceSpecies> _species;
        std::vector<std::string> _names;

        static std::vector<IceSpecies> check_species(std::vector<IceSpecies> species) ;

    public:

        // A single species
        Molecules(Grid& g, double m_mol, double T_bind, int ndust) :
            Molecules(g, std::vector<IceSpecies>{IceSpecies{m_mol, T_bind}}, ndust) {}

        Molecules(Grid& g, std::vector<IceSpecies> species, int ndust, std::vector<std::string> names = {}) ;

        int num_species() const { return (int) _species.size() ; }
        int num_dust() const { return _ndust ; }

        IceSpecies& species(int s) { return _species[s] ; }
        const IceSpecies& species(int s) const { return _species[s] ; }

        const std::string& name(int s) const { return _names[s] ; }

        void set_T_bind(double T, int s=0) {
            _species[s].T_bind = T;
        }

        // Base name of the output files of species s
        std::string file_base(int s) const ;

        // Write / read mol_<name>_<out>.dat for every species
        void write(std::filesystem::path dir, const std::string& out) const ;
        void read(std::filesystem::path dir, const std::string& out) ;

        Field3D<double> vap ;
        Field4D<double> ice ;
};

// Kept so that code written for a single species still compiles
using Molecule = Molecules ;


/* class MoleculesRef
 *
 * Reference to Molecules for use in kernels, with the species parameters
 * copied in.
 */
class MoleculesRef {

    public:

        int Ns ;
        IceSpecies species[MAX_ICE_SPECIES] ;
        Field3DRef<double> vap ;
        Field4DRef<double> ice ;

        MoleculesRef(Molecules& mol) ;

        // Total over the species
        __host__ __device__
        double ice_total(int i, int j, int k) const {
            double sum = 0 ;
            for (int s=0; s<Ns; s++) sum += ice(i,j,s,k) ;
            return sum ;
        }

        __host__ __device__
        double vap_total(int i, int j) const {
            double sum = 0 ;
            for (int s=0; s<Ns; s++) sum += vap(i,j,s) ;
            return sum ;
        }
};

/* MantleModel
 *
 * How the zeroth-order (multilayer) desorption treats several species:
 *   independent : each species counts only its own monolayers, as if it
 *                 were the only ice on the grain;
 *   shared      : the species form one well-mixed mantle. Only the surface
 *                 layer desorbs, so each species' rate uses the total number
 *                 of monolayers N_tot:  R_d,s = R_s (1 - exp(-N_tot)) / N_tot.
 * The two are the same for a single species.
 */
enum class MantleModel { independent, shared } ;

// Pointers to the photodissociation heights (one array over R) of each species
struct PhotoDissHeights {
    const double* h[MAX_ICE_SPECIES] ;
} ;

class IceVapChem {

    private:

        const Grid& _g;
        FieldConstRef<double> _T;
        Field3DConstRef<double> _J;
        Field3DRef<Prims> _W;
        FieldRef<Prims> _Wg;
        SizeGridIce& _sizes;
        Molecules& _mol;
        PhotoDissHeights _h_phdiss;
        FieldRef<double> _F_UV;
        FieldRef<double> _mu;
        double _mu_HHe;
        double _floor;
        WavelengthBinner& _bins;
        int _Jbin_idx;
        MantleModel _mantle = MantleModel::independent;
        Field3D<double> _drhovdt;  // Rate of change of each vapour in the last update


    public:

        // h_phdiss is used for every species; see set_photodiss_height
        IceVapChem(const Grid& g, const Field<double>& T, WavelengthBinner& bins, const Field3D<double>& J, Field3D<Prims>& W_dust, Field<Prims>& W_gas, SizeGridIce& sizes,
                        Molecules& mol, CudaArray<double>& h_phdiss, Field<double>& F_UV, Field<double>& mu, double mu_HHe, double floor = 1.e-100, double N_s = 1.5e15) ;

        void imp_update(double dt, double& dt_chem);

        // Photodissociation height of species s (vapour above it is removed)
        void set_photodiss_height(int s, CudaArray<double>& h_phdiss) {
            _h_phdiss.h[s] = h_phdiss.get() ;
        }

        void set_mantle_model(MantleModel mantle) { _mantle = mantle ; }
        MantleModel mantle_model() const { return _mantle ; }

        // heating -= sum_s L_s drho_vap,s/dt, with L_s = species(s).L_latent
        void add_latent_heating(Field<double>& heating);
        // The same, with one latent heat L_latent for every species
        void add_latent_heating(double L_latent, Field<double>& heating);

        template<typename out_type>
        void write_mol(std::filesystem::path dir, out_type out) {
            std::stringstream out_string ;
            out_string << out ;
            _mol.write(dir, out_string.str()) ;
        }

        template<typename out_type>
        void read_mol(std::filesystem::path dir, out_type out) {
            std::stringstream out_string ;
            out_string << out ;
            _mol.read(dir, out_string.str()) ;
        }

        void write_restart_file(std::filesystem::path dir, double t_chem, double dt_1percchem) ;
        void read_restart_file(std::filesystem::path dir, double& t_chem, double& dt_1percchem) ;

        double N_s;

};

class IceVapChem1D {

    private:

        const Grid& _g;
        FieldConstRef<double> _T;
        Field3DRef<Prims1D> _W;
        FieldRef<Prims1D> _Wg;
        SizeGridIce& _sizes;
        Molecules& _mol;
        double _mu;
        double _alpha;
        double _GMstar;
        double _floor;
        MantleModel _mantle = MantleModel::independent;


    public:

        IceVapChem1D(const Grid& g, const Field<double>& T, Field3D<Prims1D>& W_dust, Field<Prims1D>& W_gas, SizeGridIce& sizes,
                        Molecules& mol, double mu, double alpha, double GMstar, double floor = 1.e-100, double N_s = 1.5e15) ;

        void imp_update(double dt, double& dt_chem);

        void set_mantle_model(MantleModel mantle) { _mantle = mantle ; }
        MantleModel mantle_model() const { return _mantle ; }

        template<typename out_type>
        void write_mol(std::filesystem::path dir, out_type out) {
            std::stringstream out_string ;
            out_string << out ;
            _mol.write(dir, out_string.str()) ;
        }

        template<typename out_type>
        void read_mol(std::filesystem::path dir, out_type out) {
            std::stringstream out_string ;
            out_string << out ;
            _mol.read(dir, out_string.str()) ;
        }

        double N_s;

};

#endif// _CUDISC_ICEVAPOUR_H
