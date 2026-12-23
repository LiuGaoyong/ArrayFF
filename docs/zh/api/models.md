# 势函数与 ASE 接口

## 注册表与表达式构建器

::: arrayff.models.registry
    options:
      members:
        - available_potentials
        - build_potential
        - canonical_name
        - get_potential
        - parse_spec
        - register_potential

## 基类、加和组合势、混合加载器与外部适配器

::: arrayff.models.base.Potential
::: arrayff.models.composite.CompositePotential
::: arrayff.models.hybrid.load_lammps_hybrid
::: arrayff.models.external.base.ExternalASEPotential
::: arrayff.models.external.nequip.NequIP

## ASE 计算器适配层

::: arrayff.interfaces.ase.ArrayFFCalculator

## 对势模型（Pairwise）

::: arrayff.models.pairwise.lj.LennardJones
::: arrayff.models.pairwise.lj93.LennardJones93
::: arrayff.models.pairwise.morse.Morse
::: arrayff.models.pairwise.buck.Buckingham
::: arrayff.models.pairwise.zbl.ZBL
::: arrayff.models.pairwise.table.TabulatedPair

## 嵌入原子、键序与角向多体势

::: arrayff.models.emt.emt.EMT
::: arrayff.models.eam.eam.EAM
::: arrayff.models.adp.adp.ADP
::: arrayff.models.sw.StillingerWeber
::: arrayff.models.tersoff.Tersoff
::: arrayff.models.vashishta.vashishta.Vashishta
::: arrayff.models.meam.meam.MEAM

## 二维层间、基组样条、反应力场与色散校正

::: arrayff.models.interlayer.kc.KolmogorovCrespi
::: arrayff.models.interlayer.ilp.ILP
::: arrayff.models.snap.snap.SNAP
::: arrayff.models.snap.fit.ridge_fit
::: arrayff.models.uf.uf3.UF2
::: arrayff.models.uf.uf3.UF3
::: arrayff.models.uf.fit
    options:
      members:
        - ridge_fit
        - template
::: arrayff.models.reaxff.ReaxFF
::: arrayff.models.dispersion.DFTD3

## 电荷平衡与静电模型

::: arrayff.models.electrostatics.fixed.Coulomb
::: arrayff.models.electrostatics.QEq
::: arrayff.models.electrostatics.EEM
::: arrayff.models.electrostatics.PQEq
