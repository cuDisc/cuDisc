#ifndef _CUDISC_DUSTDYNAMICS1D_H_
#define _CUDISC_DUSTDYNAMICS1D_H_

#include "field.h"
#include "flags.h"
#include "star.h"
#include "density_view.h"
#include "coagulation/size_grid.h"

struct Prims1D {
    double Sig, v_R, v_phi, v_Z=0.;

    inline __host__ __device__ double& operator[](int i) {
        if (i==0) { return Sig; } 
        if (i==1) { return v_R; }
        if (i==2) { return v_phi; }
        return v_Z;
    } ;

    inline __host__ __device__ const double& operator[](int i) const {
        if (i==0) { return Sig; }
        if (i==1) { return v_R; }
        if (i==2) { return v_phi; }
        return v_Z;
    } ;
} ;

inline __host__ __device__ double get_rho(const Prims1D& w) { return w.Sig ; }
inline __host__ __device__ double& get_rho(Prims1D& w) { return w.Sig ; }

struct Prims ;
class Molecules ;

template<bool use_full_stokes=false>
class DustDyn1D {

     public:

        DustDyn1D(Field3D<double>& D, const Field<double>& cs, Star& star, SizeGrid& sizes, double mu, double alpha, double CFL_adv=0.4, double CFL_diff=0.1, double floor=1.e-5, double gas_floor=1.e-10) : 
            _D(D), _cs(cs), _star(star), _sizes(sizes), _mu(mu), _alpha(alpha), _CFL_adv(CFL_adv), _CFL_diff(CFL_diff), _floor(floor), _gas_floor(gas_floor) {};

        void set_CFL_adv(double cfl) {
            _CFL_adv = cfl;
        }

        void set_CFL_diff(double cfl) {
            _CFL_diff = cfl;
        }

        void set_boundaries(int flag) {
            _boundary = flag ;
        }
        int get_boundaries() const {
        return _boundary ;
        }

        void operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, double dt) ;
        void operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Molecules& mol, Field3D<double>& D_vap, double dt, SizeGrid& sizes) ;
        void operator() (Grid& g, Grid& g2D, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Field<Prims>& W_g2D, double dt) ;
        double get_CFL_limit(const Grid& g, const Field3D<Prims1D>& W_d, const Field<Prims1D>& W_g) ;
        // Including the vapour, which moves with the gas and diffuses with D_vap
        double get_CFL_limit(const Grid& g, const Field3D<Prims1D>& W_d, const Field<Prims1D>& W_g,
                             const Molecules& mol, const Field3D<double>& D_vap) ;

    private:

        // Fill the ghost cells of W and compute the donor-cell (van_leer=false)
        // or Van Leer fluxes. D is indexed by entry k % D.Nd, so one call covers
        // every species of a tracer (the ice with the dust's D, the vapours
        // with a 1-wide D).
        void compute_fluxes(Grid& g, Field3DRef<Prims1D> W, const Field<Prims1D>& W_g,
                            Field3DRef<double> flux, Field3DConstRef<double> D, bool van_leer) ;

        // One step of the dust without tracers; update_vel(W) sets the dust
        // velocities of W
        template<class VelUpdate>
        void dust_step(Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, double dt, VelUpdate update_vel) ;

        // Time step limit, including the vapour vap (which may have no entries)
        double CFL_limit(const Grid& g, const Field3D<Prims1D>& W_d, const Field<Prims1D>& W_g,
                         Field3DConstRef<double> vap, Field3DConstRef<double> D_vap) ;

        Field3DRef<double> _D;
        FieldConstRef<double> _cs;
        Star& _star;
        SizeGrid& _sizes;
        double _mu;
        double _alpha;
        double _CFL_adv;
        double _CFL_diff;
        double _floor;
        double _gas_floor;

        int _boundary = BoundaryFlags::open_R_inner | BoundaryFlags::open_R_outer;

} ;

#endif//_CUDISC_HEADERS_DUSTDYNAMICS1D_H_