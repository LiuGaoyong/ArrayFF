# 势函数与 ASE 接口

## 注册表与表达式构建器

::: arrayff.models.registry
    options:
      members:
        - available_potentials
        - build_potential
        - get_potential
        - parse_spec
        - register_potential

## 基类与加和组合势

::: arrayff.models.base.Potential
::: arrayff.models.composite.CompositePotential

## ASE 计算器适配层

::: arrayff.interfaces.ase.ArrayFFCalculator

## 代表性短程、多体与色散模型

::: arrayff.models.pairwise.lj.LennardJones
::: arrayff.models.pairwise.morse.Morse
::: arrayff.models.pairwise.buck.Buckingham
::: arrayff.models.pairwise.zbl.ZBL
::: arrayff.models.emt.emt.EMT
::: arrayff.models.eam.eam.EAM
::: arrayff.models.meam.meam.MEAM
::: arrayff.models.sw.StillingerWeber
::: arrayff.models.tersoff.Tersoff
::: arrayff.models.reaxff.ReaxFF
::: arrayff.models.dispersion.DFTD3

## 电荷平衡与静电模型

::: arrayff.models.electrostatics.fixed.Coulomb
::: arrayff.models.electrostatics.QEq
::: arrayff.models.electrostatics.EEM
::: arrayff.models.electrostatics.PQEq
