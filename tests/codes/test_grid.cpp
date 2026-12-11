/*
    Tests of the radial cell edges of Grid, for each RadialSpacing:

      1. the active domain is exactly [Rmin, Rmax];
      2. the spacing is uniform (in R, log R or R^R_power), ghost cells included;
      3. the edges increase and are positive.
*/
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

#include "constants.h"
#include "grid.h"

int n_fail = 0 ;

void check(bool ok, const std::string& what, double value) {
    std::cout << "  " << (ok ? "pass" : "FAIL") << ": " << what << " = " << value << "\n" ;
    if (!ok) n_fail++ ;
}

void run_tests(RadialSpacing spacing, const std::string& name) {

    Grid::params p;
    p.NR = 100; p.Nphi = 10; p.Nghost = 2;
    p.Rmin = 20.*au; p.Rmax = 500.*au;   // ghost edges of the linear grid at R > 0
    p.theta_min = 0.; p.theta_max = M_PI/6.;
    p.R_spacing = spacing;
    p.R_power = 0.5;
    Grid g(p);

    std::cout << name << " radial spacing:\n" ;

    check(g.Re(g.Nghost) == p.Rmin && g.Re(g.NR + g.Nghost) == p.Rmax,
          "1. Re(Nghost) / Rmin - 1 + Re(NR+Nghost) / Rmax - 1",
          (g.Re(g.Nghost)/p.Rmin - 1) + (g.Re(g.NR + g.Nghost)/p.Rmax - 1)) ;

    // Spacing in the variable x(R) in which the grid is uniform
    auto x = [&](double R) {
        switch (spacing) {
          case RadialSpacing::log:   return std::log(R) ;
          case RadialSpacing::power: return std::pow(R, p.R_power) ;
          default:                   return R ;
        }
    } ;
    double dx = (x(p.Rmax) - x(p.Rmin)) / p.NR ;
    double err = 0 ;
    bool increasing = g.Re(0) > 0 ;
    for (int i=0; i < g.NR + 2*g.Nghost; i++) {
        err = std::max(err, std::abs((x(g.Re(i+1)) - x(g.Re(i))) / dx - 1)) ;
        increasing = increasing && g.Re(i+1) > g.Re(i) && g.Rc(i) > g.Re(i) && g.Rc(i) < g.Re(i+1) ;
    }
    check(err < 1e-10, "2. max |dx / dx_uniform - 1|", err) ;
    check(increasing, "3. edges positive, increasing, centres inside cells", increasing) ;
}

int main() {
    run_tests(RadialSpacing::linear, "linear") ;
    run_tests(RadialSpacing::log, "log") ;
    run_tests(RadialSpacing::power, "power") ;

    if (n_fail) {
        std::cout << n_fail << " check(s) FAILED\n" ;
        return 1 ;
    }
    std::cout << "All checks passed\n" ;
    return 0 ;
}
