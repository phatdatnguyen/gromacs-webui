"""Import a single ligand from a GROMACS-format CGenFF export."""

import re
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path, PurePosixPath

from path_security import MAX_EDITABLE_TEXT_BYTES
from utils import (LIGAND_RESNAME, _gromacs_include_name, _gromacs_section_name,
                   is_charmm_force_field, rename_pdb_residues)

SOURCE = "ligand.top"
MOLECULE = "ligand_cgenff.itp"
COMPANIONS = ".webui_cgenff"
COORDINATES = "ligand_cgenff.pdb"
WATER_FILES = {"tip3p.itp", "tip3p_original.itp", "spc.itp", "spce.itp", "tip4p.itp",
               "tip4pew.itp", "tip5p.itp", "opc.itp", "ions.itp"}


class MissingParameters(ValueError):
    """Additional files from the same CGenFF export are needed."""

    def __init__(self, names: set[str]):
        super().__init__("Missing files in the CGenFF ZIP: " + ", ".join(sorted(names)) + ".")


def check_parameter_size(size: int, total: int) -> None:
    if size > MAX_EDITABLE_TEXT_BYTES or total > 4 * MAX_EDITABLE_TEXT_BYTES:
        raise ValueError("The selected CGenFF topology or its companions exceed the import size limit.")


def import_zip(archive: Path, source: Path, companions: Path) -> tuple[str, set[str], bool]:
    """Copy only the selected topology, its sibling pose and referenced ligand parameters."""
    with zipfile.ZipFile(archive) as bundle:
        members = {}
        for info in bundle.infolist():
            if info.is_dir():
                continue
            name = PurePosixPath(info.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in info.filename:
                raise ValueError(f"Invalid path in CGenFF ZIP: {info.filename}")
            if name in members:
                raise ValueError(f"Duplicate file in CGenFF ZIP: {name}")
            members[name] = info
        tops = [name for name in members if name.suffix.lower() == ".top"
                and not any(part.endswith(".ff") or part == "__MACOSX" for part in name.parts)]
        if len(tops) != 1:
            raise ValueError("The CGenFF ZIP must contain one standalone ligand .top file.")
        top = tops[0]
        origins = {}
        total = 0

        def copy_member(name: PurePosixPath, target: Path) -> None:
            nonlocal total
            if target in origins:
                if origins[target] != name:
                    raise ValueError(f"Ambiguous CGenFF companion filename: {target.name}")
                return
            info = members[name]
            total += info.file_size
            check_parameter_size(info.file_size, total)
            target.write_bytes(bundle.read(info))
            origins[target] = name

        def load_include(parent: Path, relative: Path) -> None:
            name = origins[parent].parent / relative.as_posix()
            target = companions / relative.name
            if target in origins and origins[target] != name:
                raise ValueError(f"Ambiguous CGenFF companion filename: {relative.name}")
            if name in members:
                copy_member(name, target)

        copy_member(top, source)
        pdb = top.with_suffix(".pdb")
        if pdb not in members:
            raise ValueError(f"The CGenFF ZIP needs the matching ligand structure {pdb.name} beside {top.name}.")
        pose = companions / COORDINATES
        copy_member(pdb, pose)
        with pose.open() as handle:
            atom_names = [line[12:16].strip() for line in handle if line.startswith(("ATOM  ", "HETATM"))]
        rename_pdb_residues(str(pose))
        return molecule_text(source, companions, load_include, coordinate_atom_names=atom_names)


def imported_pose(job: Path) -> str | None:
    """The public copy of the coordinates from the current archive."""
    stored = job / COMPANIONS
    if stored.is_dir() and not stored.is_symlink():
        for pose in stored.glob("ligand_cgenff*.pdb"):
            public = job / pose.name
            if pose.is_file() and not pose.is_symlink() and public.is_file() and not public.is_symlink():
                return pose.name
    return None


def molecule_text(source: Path, companions: Path,
                  load_include: Callable[[Path, Path], None] | None = None, *,
                  coordinate_atom_names: list[str] | None = None) -> tuple[str, set[str], bool]:
    """Keep ligand parameters and interactions, dropping standalone system definitions."""
    lines = []
    missing = set()
    default_posres = False
    expanded_bytes = 0

    if companions.is_symlink():
        raise ValueError("Invalid CGenFF companion directory.")

    def expand(path: Path, parents: set[Path]) -> Iterator[str]:
        nonlocal default_posres, expanded_bytes
        if path in parents:
            raise ValueError(f"Circular CGenFF include involving {path.name}.")
        size = path.stat().st_size
        expanded_bytes += size
        check_parameter_size(size, expanded_bytes)
        water_depth = 0
        for line in path.read_text(encoding="utf-8-sig").splitlines(keepends=True):
            directive = line.partition(";")[0].strip()
            if water_depth:
                if re.match(r"^#\s*(if|ifdef|ifndef)\b", directive):
                    water_depth += 1
                elif re.match(r"^#\s*endif\b", directive):
                    water_depth -= 1
                continue
            if re.fullmatch(r"#\s*ifdef\s+POSRES_WATER", directive):
                water_depth = 1
                continue
            include = _gromacs_include_name(line)
            if include is None:
                if re.match(r"^\s*#\s*include\b", line):
                    raise ValueError(f"Unsupported CGenFF include in {path.name}: {line.strip()}")
                yield line
                continue
            parts = Path(include)
            if (parts.is_absolute() or ".." in parts.parts or "\\" in include
                    or not re.fullmatch(r"[\w.+-]+", parts.name)):
                raise ValueError(f"Invalid CGenFF include path: {include}")
            field_file = len(parts.parts) == 2 and parts.parent.name.endswith(".ff")
            if field_file and parts.name == "forcefield.itp":
                if not is_charmm_force_field(parts.parent.stem):
                    raise ValueError(f"Expected a CHARMM force field in {include}.")
                continue
            if field_file and parts.name in WATER_FILES:
                continue
            if parts.suffix.lower() not in {".itp", ".prm"}:
                raise ValueError(f"Unsupported CGenFF companion: {include}")
            child = companions / parts.name
            if load_include is not None:
                load_include(path, parts)
            if child.is_symlink():
                raise ValueError(f"Invalid CGenFF companion: {parts.name}")
            if child.is_file():
                yield from expand(child, parents | {path})
                yield "\n"
            elif parts.name == "posre.itp":
                default_posres = True
                yield "; WEBUI_CGENFF_HEAVY_ATOM_RESTRAINTS\n"
            else:
                missing.add(parts.name)
        if water_depth:
            raise ValueError(f"Unterminated POSRES_WATER block in {path.name}.")

    section = ""
    molecule = None
    molecule_rows = []
    atoms = []
    residues = set()
    system_part = False
    for line in expand(source, set()):
        header = _gromacs_section_name(line)
        if header:
            section = header
            if section in {"system", "molecules"}:
                system_part = True
        data = line.partition(";")[0].strip()
        if system_part:
            if section == "molecules" and data and not header and not data.startswith("#"):
                molecule_rows.append(data.split())
            continue
        if section == "defaults":
            continue
        if re.match(r"^#\s*ifdef\s+POSRES\s*$", data):
            line = "#ifdef POSRES_LIG\n"
        if not header and data and not data.startswith("#"):
            fields = data.split()
            if section == "moleculetype":
                if molecule is not None or len(fields) != 2:
                    raise ValueError("The CGenFF topology must define exactly one ligand molecule type.")
                molecule = fields[0]
            if section == "atoms":
                if len(fields) < 7 or fields[0] != str(len(atoms) + 1):
                    raise ValueError("Invalid atom numbering or incomplete CGenFF [ atoms ] row.")
                residues.add((fields[2], fields[3]))
                atoms.append((fields[0], fields[4], fields[7] if len(fields) >= 8 else None))
                # Match the canonical residue name used by the ligand PDB uploader.
                fields[3] = LIGAND_RESNAME
                comment = line.partition(";")[2].rstrip()
                line = " ".join(fields) + (f" ;{comment}" if comment else "") + "\n"
        lines.append(line)
    if not molecule or not atoms:
        if missing:
            raise MissingParameters(missing)
        raise ValueError("The CGenFF topology has no ligand molecule with an [ atoms ] section.")
    if len(residues) != 1 or (molecule_rows and molecule_rows != [[molecule, "1"]]):
        raise ValueError("The CGenFF export must describe one copy of a single-residue ligand.")
    if coordinate_atom_names is not None and coordinate_atom_names != [name for _, name, _ in atoms]:
        raise ValueError("The ligand PDB atoms must match the topology in number, names and order.")
    text = "".join(lines)
    if default_posres:
        if any(mass is None for _, _, mass in atoms):
            missing.add("posre.itp")
        else:
            heavy = [nr for nr, _, mass in atoms if float(mass) > 2.5]
            restraints = "[ position_restraints ]\n" + "".join(
                f"{nr} 1 1000 1000 1000\n" for nr in heavy)
            text = text.replace("; WEBUI_CGENFF_HEAVY_ATOM_RESTRAINTS\n", restraints)
    return text, missing, default_posres and "posre.itp" not in missing
