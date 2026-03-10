#!/usr/bin/env python
"""
run_rbfe.py -- CLI for Relative Binding Free Energy calculations with OpenFE.

Usage examples
--------------
# From SMILES (no external files needed):
  python run_rbfe.py --smiles-a "CCO" --smiles-b "CCCO" \
      --name-a ethanol --name-b propanol

# From SDF files + optional protein PDB:
  python run_rbfe.py --sdf-a lig_a.sdf --sdf-b lig_b.sdf \
      --protein protein.pdb --production-ps 50 --lambda-windows 5

# Dry run (setup only, no MD):
  python run_rbfe.py --smiles-a "CCO" --smiles-b "CCCO" --dry-run
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

import openfe
from openfe.protocols.openmm_rfe import RelativeHybridTopologyProtocol
from openff.units import unit as offunit
from rdkit import Chem
from rdkit.Chem import AllChem


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def smc_from_smiles(smiles: str, name: str) -> openfe.SmallMoleculeComponent:
    """Create a 3-D SmallMoleculeComponent from a SMILES string."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(mol, AllChem.ETKDGv3()) < 0:
        raise RuntimeError(f"Could not embed 3-D coords for {smiles}")
    AllChem.MMFFOptimizeMolecule(mol)
    return openfe.SmallMoleculeComponent(mol, name=name)


def smc_from_sdf(path: str, name: str | None = None) -> openfe.SmallMoleculeComponent:
    """Load the first molecule from an SDF file."""
    supplier = Chem.SDMolSupplier(path, removeHs=False)
    mol = next(iter(supplier))
    if mol is None:
        raise ValueError(f"Could not read molecule from {path}")
    if mol.GetNumConformers() == 0:
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        AllChem.MMFFOptimizeMolecule(mol)
    final_name = name or mol.GetProp("_Name") if mol.HasProp("_Name") else pathlib.Path(path).stem
    return openfe.SmallMoleculeComponent(mol, name=final_name)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run an RBFE calculation between two ligands using OpenFE.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Ligand inputs (SMILES or SDF — at least one pair required)
    lig = p.add_argument_group("Ligand inputs (provide SMILES or SDF for each)")
    lig.add_argument("--smiles-a", help="SMILES for ligand A")
    lig.add_argument("--smiles-b", help="SMILES for ligand B")
    lig.add_argument("--sdf-a", help="SDF file for ligand A")
    lig.add_argument("--sdf-b", help="SDF file for ligand B")
    lig.add_argument("--name-a", default="ligand_A", help="Name for ligand A")
    lig.add_argument("--name-b", default="ligand_B", help="Name for ligand B")

    # Protein
    p.add_argument("--protein", help="Protein PDB file (optional; omit for solvent-only leg)")

    # Protocol settings
    proto = p.add_argument_group("Protocol settings")
    proto.add_argument("--minimization-steps", type=int, default=100)
    proto.add_argument("--equilibration-ps", type=float, default=10.0,
                       help="Equilibration length in picoseconds")
    proto.add_argument("--production-ps", type=float, default=50.0,
                       help="Production length in picoseconds")
    proto.add_argument("--lambda-windows", type=int, default=5)
    proto.add_argument("--n-replicas", type=int, default=5)
    proto.add_argument("--repeats", type=int, default=1)
    proto.add_argument("--platform", default="CPU", choices=["CPU", "CUDA", "OpenCL"],
                       help="OpenMM compute platform")

    # Output
    p.add_argument("-o", "--output", default="results.json", help="Output JSON path")
    p.add_argument("--workdir", default=None, help="Working directory (default: auto tmpdir)")
    p.add_argument("--dry-run", action="store_true",
                   help="Set up the DAG but do not execute")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # --- Load ligands --------------------------------------------------------
    if args.smiles_a and args.smiles_b:
        lig_a = smc_from_smiles(args.smiles_a, args.name_a)
        lig_b = smc_from_smiles(args.smiles_b, args.name_b)
    elif args.sdf_a and args.sdf_b:
        lig_a = smc_from_sdf(args.sdf_a, args.name_a)
        lig_b = smc_from_sdf(args.sdf_b, args.name_b)
    else:
        print("ERROR: Provide either --smiles-a/--smiles-b or --sdf-a/--sdf-b",
              file=sys.stderr)
        return 1

    print(f"Ligand A: {lig_a.name}")
    print(f"Ligand B: {lig_b.name}")

    # --- Build chemical systems ----------------------------------------------
    solvent = openfe.SolventComponent()
    components: dict = {"ligand": None, "solvent": solvent}

    if args.protein:
        protein = openfe.ProteinComponent.from_pdb_file(args.protein)
        components["protein"] = protein
        print(f"Protein loaded: {args.protein}")

    components["ligand"] = lig_a
    system_a = openfe.ChemicalSystem(dict(components), name=f"{lig_a.name}_system")
    components["ligand"] = lig_b
    system_b = openfe.ChemicalSystem(dict(components), name=f"{lig_b.name}_system")

    # --- Atom mapping --------------------------------------------------------
    mapper = openfe.KartografAtomMapper()
    mappings = list(mapper.suggest_mappings(lig_a, lig_b))
    if not mappings:
        print("ERROR: No atom mapping found between the two ligands.", file=sys.stderr)
        return 1
    mapping = mappings[0]
    print(f"Atom mapping: {len(mapping.componentA_to_componentB)} core pairs")

    # --- Protocol settings ---------------------------------------------------
    settings = RelativeHybridTopologyProtocol.default_settings()
    settings.simulation_settings.minimization_steps = args.minimization_steps
    settings.simulation_settings.equilibration_length = args.equilibration_ps * offunit.picosecond
    settings.simulation_settings.production_length = args.production_ps * offunit.picosecond
    settings.simulation_settings.time_per_iteration = 1.0 * offunit.picosecond
    settings.simulation_settings.real_time_analysis_interval = max(10.0, args.production_ps / 5) * offunit.picosecond
    settings.simulation_settings.real_time_analysis_minimum_time = 10.0 * offunit.picosecond
    settings.simulation_settings.n_replicas = args.n_replicas
    settings.lambda_settings.lambda_windows = args.lambda_windows
    settings.protocol_repeats = args.repeats
    settings.engine_settings.compute_platform = args.platform

    protocol = RelativeHybridTopologyProtocol(settings=settings)
    print(f"Protocol: {args.lambda_windows} windows, {args.production_ps} ps production, "
          f"{args.repeats} repeat(s), platform={args.platform}")

    # --- Transformation + DAG ------------------------------------------------
    transformation = openfe.Transformation(
        stateA=system_a,
        stateB=system_b,
        protocol=protocol,
        mapping=mapping,
        name=f"{lig_a.name}_to_{lig_b.name}",
    )
    dag = transformation.create()
    units = list(dag.protocol_units)
    print(f"DAG created with {len(units)} unit(s)")

    if args.dry_run:
        print("Dry run — DAG not executed.")
        for pu in units:
            print(f"  - {pu.__class__.__name__}: {pu.name}")
        return 0

    # --- Execute -------------------------------------------------------------
    workdir = pathlib.Path(args.workdir) if args.workdir else pathlib.Path(tempfile.mkdtemp(prefix="rbfe_"))
    workdir.mkdir(parents=True, exist_ok=True)
    print(f"Working directory: {workdir}")

    dag_result = openfe.execute_DAG(
        dag,
        shared_basedir=workdir / "shared",
        scratch_basedir=workdir / "scratch",
    )

    if not dag_result.ok():
        print("ERROR: DAG execution failed.", file=sys.stderr)
        for unit_result in dag_result.protocol_unit_results:
            if not unit_result.ok():
                print(f"  Failed unit: {unit_result}", file=sys.stderr)
        return 1

    # --- Gather results ------------------------------------------------------
    protocol_result = protocol.gather([dag_result])
    ddg = protocol_result.get_estimate()
    uncertainty = protocol_result.get_uncertainty()

    results = {
        "ligand_A": lig_a.name,
        "ligand_B": lig_b.name,
        "DDG": float(ddg.m),
        "uncertainty": float(uncertainty.m),
        "unit": str(ddg.u),
        "settings": {
            "lambda_windows": args.lambda_windows,
            "production_ps": args.production_ps,
            "repeats": args.repeats,
            "platform": args.platform,
        },
    }

    out_path = pathlib.Path(args.output)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nDDG ({lig_a.name} -> {lig_b.name}) = {ddg:.3f} +/- {uncertainty:.3f}")
    print(f"Results written to {out_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
