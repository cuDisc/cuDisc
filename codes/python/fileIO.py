import os 
import numpy as np


class Grid:
    def __init__(self, NR, NZ, data):

        self.NR = NR 
        self.NZ = NZ

        if not data.shape[0] == NR*NZ*3:
            self.R_e = data[:NR+1]
            self.R_c = data[NR+1:2*NR+1]
            data = data[2*NR+1:]

            self.tan_th_e = data[:NZ+1]
            self.tan_th_c = data[NZ+1:2*NZ+1]
            data = data[2*NZ+1:]

            self.Z = np.outer(self.R_c, self.tan_th_c)
            self.R = np.outer(self.R_c, np.ones_like(self.tan_th_c))
            self.vol = data.reshape(NR, NZ)
        else:
            data = data.reshape(NR, NZ, 3)
            self.R  = data[:,:, 0]
            self.Z  = data[:,:, 1]
            self.vol = data[:,:, 2]

            self.R_c = self.R[:, 0]
            self.tan_th_c = self.Z[0] / self.R_c[0]
            
class WleGrid: 

    def __init__(self, Nwle, Nbands, wle):

        self.Nwle = Nwle
        self.Nbands = Nbands
        self.wle = wle

        n_sub = int((Nwle-1) / Nbands )
        n_rem = int((Nwle-1) - Nbands*n_sub )
        edges = np.zeros(Nbands-1)
        bands = np.zeros(Nbands)
            
        l = 0; 
        for i in range(Nbands-1):
            l += int(n_sub + (i < n_rem)) 
            edges[i] = np.sqrt(wle[l] * wle[l+1]) 
        assert(l + n_sub == Nwle-1) ; 
        for i in range(1, Nbands-1):
            bands[i] = np.sqrt(edges[i-1]*edges[i]) 

        bands[0] = edges[0] * edges[0] / bands[1] 
        bands[Nbands-1] = edges[Nbands-2] * edges[Nbands-2] / bands[Nbands-2] 

        self.bands = bands
        self.band_edges = edges

class FieldData:
    def __init__(self, rho, vR, vphi, vZ):
        self.rho = rho
        self.vR = vR
        self.vphi= vphi
        self.vZ = vZ

    @classmethod
    def create_empty(cls, shape):
        return FieldData(
            np.full(shape, np.nan),
            np.full(shape, np.nan),
            np.full(shape, np.nan),
            np.full(shape, np.nan)
        )
    
    def __getitem__(self, item):
        return FieldData(
            self.rho[item], self.vR[item], self.vphi[item], self.vZ[item]
        )
    
    def __setitem__(self, item, field):
        self.rho[item] = field.rho
        self.vR[item] = field.vR
        self.vphi[item] = field.vphi
        self.vZ[item] = field.vZ

class FieldData1D:
    def __init__(self, Sigma, vR):
        self.Sigma = Sigma
        self.vR = vR

    @classmethod
    def create_empty(cls, shape):
        return FieldData1D(
            np.full(shape, np.nan),
            np.full(shape, np.nan)
        )
    
    def __getitem__(self, item):
        return FieldData1D(
            self.Sigma[item], self.vR[item]
        )
    
    def __setitem__(self, item, field):
        self.Sigma[item] = field.Sigma
        self.vR[item] = field.vR

class TempData:
    def __init__(self, T, J):
        self.T = T
        self.J = J

    @classmethod
    def create_empty(cls, shape, num_bands):
        return TempData(
            np.full(shape, np.nan),
            np.full(tuple(shape) + (num_bands,), np.nan),
        )
    
    def __getitem__(self, item):
        return TempData(
            self.T[item], self.J[item],
        )
    
    def __setitem__(self, item, field):
        self.T[item] = field.T
        self.J[item] = field.J

class SizeGrid:
    def __init__(self, mass, size):
        self.m_e = mass 
        self.a_e = size
        self.m_c = 0.5*(mass[1:] + mass[:-1])

        D = np.log(mass[1:]/mass[:-1])/np.log(size[1:]/size[:-1])
        self.a_c = size[:-1] * (self.m_c/mass[:-1])**(1/D)

class GrainProps:
    def __init__(self, a, rho):
        self.a   = a
        self.rho = rho

class OpacData:
    def __init__(self, wle, sizes, kappa_abs, kappa_sca):
        self.wle = wle
        self.sizes = sizes
        self.kappa_abs = kappa_abs
        self.kappa_sca = kappa_sca

class Molecule:
    def __init__(self, vap, ice):
        self.vap = vap
        self.ice = ice
        
class Molecule1D:
    def __init__(self, vap, ice):
        self.vap = vap
        self.ice = ice

class BinnedData1D:
    def __init__(self, Sig_d, Sig_i, m_bins, a_bins, a_e_bins, Sig_d_int, Sig_i_int, dens_binned):
        self.Sig_d = Sig_d
        self.Sig_i = Sig_i
        self.m_bins = m_bins
        self.a_bins = a_bins
        self.a_e_bins = a_e_bins
        self.Sig_d_int = Sig_d_int
        self.Sig_i_int = Sig_i_int
        self.rho_m = dens_binned

class BinnedData:
    def __init__(self, rho_d, rho_i, Sig_d, Sig_i, m, a, a_e, rho_d_int, rho_i_int, Sig_d_int, Sig_i_int, dens_binned):
        self.rho_d = rho_d
        self.rho_i = rho_i
        self.Sig_d = Sig_d
        self.Sig_i = Sig_i
        self.m = m
        self.a = a
        self.a_e = a_e
        self.rho_d_int = rho_d_int
        self.rho_i_int = rho_i_int
        self.Sig_d_int = Sig_d_int
        self.Sig_i_int = Sig_i_int
        self.rho_m = dens_binned

class CuDiscModel:
    """Read the outputs from a cuDisc simulation
    
    Parameters
    ----------
    sim_dir : string, None
        Base directory of the simulation output.#
    prim_base : sting, default="dens"
        Base string of the files containing the primitive quantities.
        prim_base="dens" is always correct for current code versions.
    """
    def __init__(self, sim_dir=None, prim_base="dens"):
        if sim_dir is None:
            sim_dir = os.getcwd() 
        self.sim_dir = sim_dir

        self.grid = self.load_grid()
        self._prim_base = prim_base

        self._temp_base = 'temp'

    def load_grid(self):
        grid_file = os.path.join(self.sim_dir, '2Dgrid.dat')

        try:
            NR, NZ = np.fromfile(grid_file, dtype=np.intc, count=2)
            data = np.fromfile(grid_file, dtype=np.double, 
                               offset=2*np.dtype(np.intc).itemsize)
        except IOError:
            raise AttributeError("Could not find the grid file (2Dgrid.dat) "
                                 "in the simulation directory")

        return Grid(NR, NZ,data)

    def load_subgrid(self, index):
        grid_file = os.path.join(self.sim_dir, '2Dgrid_sub'+str(index)+'.dat')

        try:
            NR, NZ = np.fromfile(grid_file, dtype=np.intc, count=2)
            data = np.fromfile(grid_file, dtype=np.double, 
                               offset=2*np.dtype(np.intc).itemsize)
        except IOError:
            raise AttributeError("Could not find the grid file (2Dgrid_sub"+str(index)+".dat) "
                                 "in the simulation directory")

        return Grid(NR, NZ,data)
    
    def load_wle_grids(self):
        wle_file = os.path.join(self.sim_dir, 'wle_grid.dat')

        try:
            Nwle, Nbands = np.fromfile(wle_file, dtype=np.intc, count=2)
            wle = np.fromfile(wle_file, dtype=np.double, 
                            offset=2*np.dtype(np.intc).itemsize, count=Nwle)
        except IOError:
            raise AttributeError("Could not find the grid file (2Dgrid.dat) "
                                 "in the simulation directory")
        
        return WleGrid(Nwle, Nbands, wle)

    def load_grain_sizes(self):
        size_file = os.path.join(self.sim_dir, "grains.sizes")
        try:
            m_e, a = np.genfromtxt(size_file, unpack=True)
        except IOError:
            raise AttributeError("Could not find the grain sizes (grains.sizes) "
                                 "in the simulation directory")
        return SizeGrid(m_e, a)

    def has_grain_props(self):
        """Whether the simulation wrote the grain properties (grain_props_*.dat)"""
        return os.path.exists(os.path.join(self.sim_dir, 'grain_props_0.dat'))

    def has_molecules(self, species=None):
        """Whether the simulation wrote molecule data (mol_*.dat, or
        mol_<species>_*.dat for one of several species)"""
        return os.path.exists(os.path.join(self.sim_dir, f'{self._mol_base(species)}_0.dat'))

    def mol_species(self):
        """Names of the ice/vapour species with their own output files
        (mol_<name>_*.dat); empty for a run with a single unnamed species,
        which writes mol_*.dat"""
        files = os.listdir(self.sim_dir)
        return sorted(f[4:-6] for f in files
                      if f.startswith('mol_') and f.endswith('_0.dat') and f != 'mol_0.dat')

    @staticmethod
    def _mol_base(species):
        """File base name of the molecule data: mol for a single unnamed
        species, otherwise mol_<species>"""
        return 'mol' if species is None else f'mol_{species}'


    def load_grain_props_snap(self, snap_num):
        """Load the grain properties (a, rho) for a single snapshot"""
        (NR, NZ, Ndust), data = self._read_snap('grain_props', snap_num)
        if data.size != NR*NZ*Ndust*2:
            raise ValueError(f"grain_props_{snap_num}.dat has {data.size} values, "
                             f"not NR*NZ*Ndust*2 = {NR*NZ*Ndust*2}")
        data = data.reshape(NR, NZ, Ndust, 2)

        return GrainProps(data[:,:,:,0], data[:,:,:,1])

    def load_grain_props(self):
        """Load the grain properties (a, rho) for all snapshots"""
        self._check_snapshots('grain_props')
        num_snaps = self._get_num_snaps()

        snap = self.load_grain_props_snap(0)
        a   = np.empty((num_snaps,) + snap.a.shape)
        rho = np.empty((num_snaps,) + snap.rho.shape)
        for n in range(num_snaps):
            if n > 0:
                snap = self.load_grain_props_snap(n)
            a[n], rho[n] = snap.a, snap.rho

        return GrainProps(a, rho)
    
    def load_opacity(self):
        opac_file = os.path.join(self.sim_dir, "interp_opacs.dat")

        n_a, n_wle = np.fromfile(opac_file, dtype=np.intc, count=2)
        data = np.fromfile(opac_file, dtype=np.double, 
                           offset=2*np.dtype(np.intc).itemsize)
        data = data.reshape(n_a, n_wle, 2)

        sizes = self.load_grain_sizes().a_c

        return OpacData(None, sizes, data[:,:,0], data[:,:,1])
    
    def load_output_times(self):
        for fname in ("2Dtimes.txt", "time_snapshots.txt"):
            path = os.path.join(self.sim_dir, fname)
            try:
                return np.genfromtxt(path)
            except IOError:
                continue
        raise AttributeError(
            "Could not find '2Dtimes.txt' or 'time_snapshots.txt' in the simulation directory"
        )

    def load_prims(self, snap_num):

        if self._prim_base is None:
            self._prim_base = self._get_prim_file_base()

        snap_file = os.path.join(self.sim_dir, f'{self._prim_base}_{snap_num}.dat')

        NR, NZ, Ndust = np.fromfile(snap_file, dtype=np.intc, count=3)
        data = np.fromfile(snap_file, dtype=np.double, offset=3*np.dtype(np.intc).itemsize)
            
        # First try the case with surface density:
        try:
            data = data.reshape(NR, 4*(Ndust+1)*NZ + 1)
            Sigma_g = data[:,-1]
            data = data[:,:-1].reshape(NR, NZ, 4*(Ndust+1))
        except ValueError:
            # Read without surface density
            data = data.reshape(NR, NZ, 4*(Ndust+1))
            Sigma_g = None
        
        g = FieldData(data[:,:,0], data[:,:,1], data[:,:,2], data[:,:,3])
        if Sigma_g is not None:
            g.Sigma = Sigma_g

        data = data[:,:,4:]
        data = data.reshape(NR, NZ, Ndust, 4)

        d = FieldData(data[:,:,:,0], data[:,:,:,1], data[:,:,:,2], data[:,:,:,3])

        return g, d 

    def load_dens1D(self, snap_num):

        snap_file = os.path.join(self.sim_dir, f'dens1D_{snap_num}.dat')

        NR, Ndust = np.fromfile(snap_file, dtype=np.intc, count=2)
        data = np.fromfile(snap_file, dtype=np.double, offset=2*np.dtype(np.intc).itemsize)

        data = data.reshape(NR, 4*(Ndust+1))

        gas = FieldData1D(data[:,0], data[:,1])

        data = data[:,4:]
        data = data.reshape(NR, Ndust, 4)

        dust = FieldData1D(data[:,:,0],data[:,:,1])

        return gas, dust 

    def load_temp(self, snap_num):
        """Get the temperature and radiation field"""
        temp_file = os.path.join(self.sim_dir, f'{self._temp_base}_{snap_num}.dat')

        NR, NZ, Nbands = np.fromfile(temp_file, dtype=np.intc, count=3)
        data = np.fromfile(temp_file, dtype=np.double, offset=3*np.dtype(np.intc).itemsize)
        data = data.reshape(NR, NZ, Nbands+1)

        return TempData(data[:,:,0], data[:,:,1:])


    def load_all_prim_data(self, subgrid=None):

        if subgrid != None:
            self.grid = self.load_subgrid(subgrid)

        NR, NZ = self.grid.NR, self.grid.NZ
        
        Ndust = self._get_num_dust_species()
        num_snaps = self._get_num_snaps()

        shape = num_snaps, NR, NZ
        gas  = FieldData.create_empty((num_snaps, NR, NZ))
        dust = FieldData.create_empty((num_snaps, NR, NZ, Ndust))

        # Add surface density, if present
        sig_gas = self._check_for_surface_density_data()
        if sig_gas:
            gas.Sigma = np.full((num_snaps, NR), np.nan)

        for n in range(num_snaps):
            try:
                gn, dn = self.load_prims(n)
                gas[n] = gn
                dust[n] = dn

                if sig_gas:
                    gas.Sigma[n] = gn.Sigma

            except IOError:
                pass
        
        if subgrid != None:
            self.grid = self.load_grid()

        return gas, dust

    def load_all_dens1D_data(self, subgrid=None):

        if subgrid != None:
            self.grid = self.load_subgrid(subgrid)

        NR = self.grid.NR
        self._prim_base = 'dens1D'
        
        Ndust = self._get_num_dust_species()
        print(Ndust)
        num_snaps = self._get_num_snaps()

        shape = num_snaps, NR
        gas  = FieldData1D.create_empty((num_snaps, NR))
        dust = FieldData1D.create_empty((num_snaps, NR, Ndust))

        for n in range(num_snaps):
            try:
                gn, dn = self.load_dens1D(n)
                gas[n] = gn
                dust[n] = dn

            except IOError:
                pass

        self._prim_base = 'dens'
        
        if subgrid != None:
            self.grid = self.load_grid()

        return gas, dust
    
    def load_all_temp_data(self, subgrid=None):

        if subgrid != None:
            self.grid = self.load_subgrid(subgrid)

        NR, NZ = self.grid.NR, self.grid.NZ
        
        Nbands = self._get_num_radiation_bands()
        num_snaps = self._get_num_snaps()

        shape = num_snaps, NR, NZ
        temp  = TempData.create_empty((num_snaps, NR, NZ), Nbands)

        for n in range(num_snaps):
            try:
                tn = self.load_temp(n)
                temp[n] = tn

            except IOError:
                pass

        if subgrid != None:
            self.grid = self.load_grid()

        return temp
                
    def load_all_data(self):
        """Load all of the simulation data"""
        gas, dust = self.load_all_prim_data()
        temp = self.load_all_temp_data()

        return self.grid, gas, dust, temp

    def load1Drun(self):
        """Load 1D run"""
        file1D = os.path.join(self.sim_dir, '1Drun.dat')
        data1D = np.genfromtxt(file1D)
        data1D = data1D.reshape(-1, self.grid.R.shape[0], 5)

        Sig_g, Sig_d, v_d, v_g = data1D[:,:,1],data1D[:,:,2],data1D[:,:,3],data1D[:,:,4]

        return Sig_g, Sig_d, v_d, v_g

    def load_mol(self, species=None):
        """Load the molecule data for all snapshots. ice is (..., Ndust) for
        files written with separate grain properties, or (..., Ndust, 3)
        (ice, a, rho) for older files with the grain properties packed in.
        With several species, give the species name (see mol_species)."""
        base = self._mol_base(species)
        self._check_snapshots(base)
        num_snaps = self._get_num_snaps()

        snap = self.load_mol_snap(0, species)
        vap = np.empty((num_snaps,) + snap.vap.shape)
        ice = np.empty((num_snaps,) + snap.ice.shape)
        for n in range(num_snaps):
            if n > 0:
                snap = self.load_mol_snap(n, species)
            vap[n], ice[n] = snap.vap, snap.ice

        return Molecule(vap, ice)

    def load_mol_snap(self, snap_num, species=None):

        base = self._mol_base(species)
        (NR, NZ, Ndust), data = self._read_snap(base, snap_num)

        if self._mol_layout(snap_num, base) == 'ice':
            data = data.reshape(NR, NZ, Ndust + 1)
            vap = data[:,:,0]
            ice = data[:,:,1:]
        else:
            data = data.reshape(NR, NZ, 3*Ndust+1)
            vap = data[:,:,0]
            ice = data[:,:,1:].reshape(NR,NZ,Ndust,3)

        return Molecule(vap, ice)

    def _read_snap(self, base, snap_num):
        """The (NR, NZ, Ndust) header and the data of {base}_{snap_num}.dat"""
        snap_file = os.path.join(self.sim_dir, f'{base}_{snap_num}.dat')
        header = tuple(int(x) for x in np.fromfile(snap_file, dtype=np.intc, count=3))
        data = np.fromfile(snap_file, dtype=np.double, offset=3*np.dtype(np.intc).itemsize)
        return header, data

    def _mol_layout(self, snap_num, base='mol'):
        """'ice' (ice only) or 'packed' (ice, a, rho), from the size of
        {base}_{snap_num}.dat"""
        snap_file = os.path.join(self.sim_dir, f'{base}_{snap_num}.dat')
        NR, NZ, Ndust = np.fromfile(snap_file, dtype=np.intc, count=3)
        n = (os.path.getsize(snap_file) - 3*np.dtype(np.intc).itemsize) // np.dtype(np.double).itemsize
        if n == NR*NZ*(Ndust+1):
            return 'ice'
        if n == NR*NZ*(3*Ndust+1):
            return 'packed'
        raise ValueError(f"{base}_{snap_num}.dat has {n} values, neither NR*NZ*(Ndust+1) "
                         f"nor NR*NZ*(3*Ndust+1) for NR, NZ, Ndust = {NR}, {NZ}, {Ndust}")

    def _check_snapshots(self, base):
        """Check that every snapshot has its {base}_*.dat, and that they all
        have the same shape (and, for mol, layout) as snapshot 0"""
        num_snaps = self._get_num_snaps()
        files = [os.path.join(self.sim_dir, f'{base}_{n}.dat') for n in range(num_snaps)]
        missing = [n for n, f in enumerate(files) if not os.path.exists(f)]
        if missing:
            raise FileNotFoundError(f"{self.sim_dir} has {num_snaps} snapshots, but no "
                                    f"{base}_*.dat for snapshots {missing}")

        def describe(n):
            header = tuple(int(x) for x in np.fromfile(files[n], dtype=np.intc, count=3))
            return header + ((self._mol_layout(n, base),) if base.startswith('mol') else ())

        first = describe(0)
        differ = [n for n in range(1, num_snaps) if describe(n) != first]
        if differ:
            raise ValueError(f"{base}_*.dat differ from snapshot 0 {first} "
                             f"in snapshots {differ}: e.g. {differ[0]} is {describe(differ[0])}")

    def load_mol1D(self, species=None):
        """Load the molecule data for all snapshots of a 1D run (taken from
        the cell at iZ = 2). ice has the same layouts as in load_mol."""
        self._check_snapshots(self._mol_base(species))
        num_snaps = self._get_num_snaps()

        snap = self.load_mol_snap(0, species)
        vap = np.empty((num_snaps,) + snap.vap[:,2].shape)
        ice = np.empty((num_snaps,) + snap.ice[:,2].shape)
        for n in range(num_snaps):
            if n > 0:
                snap = self.load_mol_snap(n, species)
            vap[n], ice[n] = snap.vap[:,2], snap.ice[:,2]

        return Molecule1D(vap, ice)

    def _get_prim_file_base(self):
        """Work out the file name used for the primitive quants"""
        valid_names = { 'dens', 'prims', 'dens1D'}
        
        files = os.listdir(self.sim_dir)
        for name in valid_names:
            if f'{name}_0.dat' in files:
                return name
        
        raise AttributeError("Could not find valid file containing initial "
                             "primitive quantities. Do you have the wrong "
                             "simulation directory, or a simulation that you "
                             "did not yet run?")
    
    def _get_num_snaps(self):
        base = self._get_prim_file_base()
        
        files = os.listdir(self.sim_dir)
        snap_nums = \
            [ (f[len(base)+1:-4]) for f in files if f.startswith(base+'_') ]
        
        if 'init' in snap_nums:
            snap_nums.remove('init')
            
        if 'restart' in snap_nums:
            snap_nums.remove('restart')
        if 'des' in snap_nums:
            snap_nums.remove('des')

        if len(snap_nums) == 0:
            return 0
        
        snap_nums = [int(f) for f in snap_nums]

        return max(snap_nums) + 1

    def _get_num_dust_species(self):
        if self._prim_base is None:
            self._prim_base = self._get_prim_file_base()

        snaps = [ f for f in os.listdir(self.sim_dir) if f.startswith(self._prim_base+'_') ]
        if len(snaps) == 0:
            return 0        

        snap_file = os.path.join(self.sim_dir, snaps[0])

        if self._prim_base != 'dens1D':
            return np.fromfile(snap_file, dtype=np.intc, count=3)[2]
        else:
            return np.fromfile(snap_file, dtype=np.intc, count=2)[1]
        
    
    def _get_num_radiation_bands(self):
        snaps = [ f for f in os.listdir(self.sim_dir) if f.startswith(self._temp_base+'_') ]
        if len(snaps) == 0:
            return 0     

        snap_file = os.path.join(self.sim_dir, snaps[0])
        return np.fromfile(snap_file, dtype=np.intc, count=3)[2]
    

    def _check_for_surface_density_data(self):
        """Check whether the snapshots contain surface density data"""
        
        snaps = [ f for f in os.listdir(self.sim_dir) if f.startswith(self._prim_base+'_') ]
        
        if len(snaps) == 0:
            return False
        
        snap_file = os.path.join(self.sim_dir, snaps[0])
        NR, NZ, Ndust = np.fromfile(snap_file, dtype=np.intc, count=3)

        data = np.fromfile(snap_file, dtype=np.double, offset=3*np.dtype(np.intc).itemsize)
        try:
            data = data.reshape(NR, 4*(Ndust+1)*NZ + 1)
            return True
        except ValueError:
            return False
        
    def compute_1Dbinned_profiles(self, dust, mol, sizes, rho_mi, rho_ms, grain_props=None):
        """
        Compute binned surface densities and related arrays.

        Parameters
        ----------
        dust : object
            Dust density object from the simulation (must have .Sigma).
        mol : object
            mol ice/molecule object from the simulation (must have .ice array).
        sizes : object
            Grain size information (must have .m_c array).
        rho_mi : double
            Ice internal density
        rho_ms : double
            Base dust internal density
        grain_props : GrainProps, optional
            Grain properties (a, rho) loaded separately (new file format). If
            not provided, falls back to the old format where size/density
            were stored in mol.ice[...,1] and mol.ice[...,2].

        Returns
        -------
        BinnedData1D object
        """
        if grain_props is not None:
            # New format: grain size/density from grain_props, ice mass from mol.ice directly
            m_new = (4. / 3.) * np.pi * grain_props.rho * grain_props.a**3
            ice_dens = mol.ice
        else:
            # Old format: ice mass, size, density all packed into mol.ice
            m_new = (4. / 3.) * np.pi * mol.ice[:, :, :, 2] * mol.ice[:, :, :, 1]**3
            ice_dens = mol.ice[..., 0]

        m_bins = np.logspace(
            np.log10(sizes.m_c[0]),
            np.log10(sizes.m_c[-1]),
            int(sizes.m_c.shape[0] * 0.54)
        )

        # Initialize binned arrays
        shape = (*m_new.shape[:-1], m_bins.shape[0])  # Add bin dimension
        Sig_binned = np.zeros(shape)
        Sig_ice_binned = np.zeros(shape)

        # Create an index grid for all dimensions except the last
        grid_indices = np.indices(m_new.shape[:-1])

        for i in range(m_new.shape[-1]):
            # Find bin indices for current mass slice
            ind = np.clip(m_bins.searchsorted(m_new[..., i]) - 1, 0, len(m_bins) - 2)

            # Calculate interpolation weights
            m_l, m_u = m_bins[ind], m_bins[ind + 1]
            eps = (m_u - m_new[..., i]) / (m_u - m_l)

            # Prepare indices for advanced indexing
            coords = tuple(coord for coord in grid_indices)

            # Accumulate values into binned arrays
            Sig_binned[coords + (ind,)] += eps * dust.Sigma[..., i]
            Sig_binned[coords + (ind + 1,)] += (1. - eps) * dust.Sigma[..., i]
            Sig_ice_binned[coords + (ind,)] += eps * ice_dens[..., i]
            Sig_ice_binned[coords + (ind + 1,)] += (1. - eps) * ice_dens[..., i]

        rho_1 = np.maximum(1e-300, Sig_ice_binned) / (np.maximum(Sig_binned, 1e-300) * rho_mi) + 1. / rho_ms
        dens_binned = np.maximum(Sig_ice_binned + Sig_binned, 1e-300) / (np.maximum(Sig_binned, 1e-300) * rho_1)
        a_binned = ((3. * m_bins / (4. * np.pi * dens_binned)))**(1. / 3.)
        x_interp = np.sqrt(a_binned[..., :-1] * a_binned[..., 1:])  

        # Extrapolation using the geometric mean
        x_left = a_binned[..., 0]**2. / x_interp[..., 0]  
        x_right = a_binned[..., -1]**2. / x_interp[..., -1]  

        # Stack the values efficiently along the last axis
        a_bins_e_c = np.concatenate([x_left[..., np.newaxis], x_interp, x_right[..., np.newaxis]], axis=-1)

        Sig_ind = Sig_binned / np.absolute(np.diff(np.log10(a_bins_e_c), axis=-1))
        Sig_ice_ind = Sig_ice_binned / np.absolute(np.diff(np.log10(a_bins_e_c), axis=-1))

        return BinnedData1D(Sig_ind, Sig_ice_ind, m_bins, a_binned, a_bins_e_c, Sig_binned, Sig_ice_binned, dens_binned)
    
    def compute_binned_profiles(self, g, dust, mol, sizes, rho_mi, rho_ms, grain_props=None):
        """
        Compute binned surface densities and related arrays.

        Parameters
        ----------
        dust : object
            Dust density object from the simulation 
        mol : object
            mol ice/molecule object from the simulation (must have .ice array).
        sizes : object
            Grain size information (must have .m_c array).
        rho_mi : double
            Ice internal density
        rho_ms : double
            Base dust internal density
        grain_props : GrainProps, optional
            Grain properties (a, rho) loaded separately (new file format). If
            not provided, falls back to the old format where size/density
            were stored in mol.ice[...,1] and mol.ice[...,2].

        Returns
        -------
        BinnedData object
        """
        if grain_props is not None:
            # New format: grain size/density from grain_props, ice mass from mol.ice directly
            m_new = (4. / 3.) * np.pi * grain_props.rho * grain_props.a**3
            ice_dens = mol.ice
        else:
            # Old format: ice mass, size, density all packed into mol.ice
            m_new = (4. / 3.) * np.pi * mol.ice[..., 2] * mol.ice[..., 1]**3
            ice_dens = mol.ice[..., 0]

        m_bins = np.logspace(
            np.log10(sizes.m_c[0]),
            np.log10(sizes.m_c[-1]),
            int(sizes.m_c.shape[0] * 0.54)
        )

        # Initialize binned arrays
        shape = (*m_new.shape[:-1], m_bins.shape[0])  # Add bin dimension
        rho_binned = np.zeros(shape)
        rho_ice_binned = np.zeros(shape)

        # Create an index grid for all dimensions except the last
        grid_indices = np.indices(m_new.shape[:-1])

        for i in range(m_new.shape[-1]):
            # Find bin indices for current mass slice
            ind = np.clip(m_bins.searchsorted(m_new[..., i]) - 1, 0, len(m_bins) - 2)

            # Calculate interpolation weights
            m_l, m_u = m_bins[ind], m_bins[ind + 1]
            eps = (m_u - m_new[..., i]) / (m_u - m_l)

            # Prepare indices for advanced indexing
            coords = tuple(coord for coord in grid_indices)

            # Accumulate values into binned arrays
            rho_binned[coords + (ind,)] += eps * dust.rho[..., i]
            rho_binned[coords + (ind + 1,)] += (1. - eps) * dust.rho[..., i]
            rho_ice_binned[coords + (ind,)] += eps * ice_dens[..., i]
            rho_ice_binned[coords + (ind + 1,)] += (1. - eps) * ice_dens[..., i]

        rho_1 = np.maximum(1e-300, rho_ice_binned) / (np.maximum(rho_binned, 1e-300) * rho_mi) + 1. / rho_ms
        dens_binned = np.maximum(rho_ice_binned + rho_binned, 1e-300) / (np.maximum(rho_binned, 1e-300) * rho_1)
        a_binned = ((3. * m_bins / (4. * np.pi * dens_binned)))**(1. / 3.)
        x_interp = np.sqrt(a_binned[..., :-1] * a_binned[..., 1:])  

        # Extrapolation using the geometric mean
        x_left = a_binned[..., 0]**2. / x_interp[..., 0]  
        x_right = a_binned[..., -1]**2. / x_interp[..., -1]  

        # Stack the values efficiently along the last axis
        a_bins_e_c = np.concatenate([x_left[..., np.newaxis], x_interp, x_right[..., np.newaxis]], axis=-1)

        rho_ind = (rho_binned) / np.absolute(np.diff(np.log10(a_bins_e_c),axis=-1))
        rho_ice_ind = (rho_ice_binned) / np.absolute(np.diff(np.log10(a_bins_e_c),axis=-1))

        Z_e = g.R_c[:,None] * g.tan_th_e 

        Sig_binned = 2.*np.sum(rho_binned[:,:,2:-2] * np.diff(Z_e[None,:,2:-2,None],axis=2), axis=2)
        Sig_ice_binned = 2.*np.sum(rho_ice_binned[:,:,2:-2] * np.diff(Z_e[None,:,2:-2,None],axis=2), axis=2)

        Sig_ind = 2.*np.sum(rho_ind[:,:,2:-2] * np.diff(Z_e[None,:,2:-2,None],axis=2), axis=2)
        Sig_ice_ind = 2.*np.sum(rho_ice_ind[:,:,2:-2] * np.diff(Z_e[None,:,2:-2,None],axis=2), axis=2)

        return BinnedData(rho_ind, rho_ice_ind, Sig_ind, Sig_ice_ind, m_bins, a_binned, a_bins_e_c, rho_binned, rho_ice_binned, Sig_binned, Sig_ice_binned, dens_binned)


        
if __name__ == "__main__":
    disc = CuDiscModel('outputs/run_template')

    g, d = disc.load_all_prim_data()
    temp = disc.load_all_temp_data()

