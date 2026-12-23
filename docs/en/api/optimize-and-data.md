# Optimization, Data & I/O

## Structure Optimization, NEB, Dimer & Vibrations (`arrayff.optimize`)

::: arrayff.optimize
    options:
      members:
        - make_calculator
        - call_optimization
        - call_neb
        - call_dimer
        - call_dimer_displace
        - call_vib
        - OptimizationResult
        - NEBResult
        - DimerResult

## Bundled Potential Data Library (`arrayff.data`)

::: arrayff.data
    options:
      members:
        - available_kinds
        - list_potentials
        - resolve_potential
        - data_dir

## LAMMPS & Potential File Readers / Writers (`arrayff.io`)

::: arrayff.io
    options:
      members:
        - read_setfl
        - write_setfl
        - read_adp
        - write_adp
        - read_sw
        - write_sw
        - read_tersoff
        - write_tersoff
        - read_vashishta
        - write_vashishta
        - read_library
        - write_library
        - read_meam_file
        - write_meam_file
        - read_kc
        - write_kc
        - read_ilp
        - write_ilp
        - read_snap
        - write_snap
        - read_uf3
        - write_uf3_lammps
        - write_uf3_json
        - read_ffield
        - write_ffield
        - TableSection
        - read_table
        - write_table
