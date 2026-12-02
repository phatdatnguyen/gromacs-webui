"""CGenFF archive import and complex-workflow regressions."""

import inspect
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
from zipfile import ZipFile

import cgenff
import protein_ligand_complex_md_simulation as workflow
from .testing_support import WorkingDirectoryTestCase


TOP = '''; CGenFF ligand
#include "./charmm36.ff/forcefield.itp"
# include "./charmm36.ff/lig_ffbonded.itp"
[ moleculetype ]
Other 3
[ atoms ]
1 CT 1 UNL C1 1 0 12.011
2 HA 1 UNL H1 2 0 1.008
[ bonds ]
1 2 1
#ifdef POSRES
#include "posre.itp"
#endif
#include "./charmm36.ff/tip3p.itp"
#ifdef POSRES_WATER
[ position_restraints ]
1 1 123 123 123
#endif
#include "./charmm36.ff/ions.itp"
[ system ]
Ligand
[ molecules ]
Other 1
'''
PDB = ("ATOM      1  C1  UNL A   1       1.000   2.000   3.000  1.00  0.00           C\n"
       "ATOM      2  H1  UNL A   1       1.000   3.000   3.000  1.00  0.00           H\n")
PARAMS = "[ bondtypes ]\nCT HA 1 0.1 1000\n"


class MethodTests(TestCase):
    def test_ui_wires_force_field_radio_and_zip_upload(self):
        import webui

        config = webui.blocks.get_config_file()
        components = {component["id"]: component["props"] for component in config["components"]}
        deps = {dep["api_name"]: dep for dep in config["dependencies"]}
        choose = deps["ligand_topology_method_for_field"]
        radio_id, = choose["outputs"]
        radio = components[radio_id]
        self.assertEqual([v for _, v in radio["choices"]], ["ACPYPE", "CGenFF"])
        self.assertEqual(radio["value"], "ACPYPE")
        controls = deps["ligand_topology_controls"]
        self.assertEqual(controls["inputs"], [radio_id])
        self.assertEqual([components[i]["visible"] for i in controls["outputs"]], [True, False])
        upload_id = deps["on_upload_cgenff_topology"]["inputs"][-1]
        self.assertIn(".zip", components[upload_id]["file_types"])

    def test_method_and_visibility_follow_force_field(self):
        for field in ("CHARMM27", "CHARMM36m", "charmm36-jul2022"):
            self.assertEqual(workflow.ligand_topology_method_for_field(field), "CGenFF")
        self.assertEqual(workflow.ligand_topology_method_for_field("AMBER14SB"), "ACPYPE")
        for method in ("ACPYPE", "CGenFF"):
            acpype, cgenff_controls = workflow.ligand_topology_controls(method)
            self.assertEqual(acpype["visible"], method == "ACPYPE")
            self.assertEqual(cgenff_controls["visible"], method == "CGenFF")


class ImportTests(WorkingDirectoryTestCase):
    def setUp(self):
        super().setUp()
        self.job = Path(self.working_directory_path)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.export = Path(directory.name)

    def upload(self, *paths):
        _, status = workflow.on_upload_cgenff_topology(str(self.job), [str(p) for p in paths])
        return self.plain_text(status)

    def archive(self, **extra):
        path = self.export / "ligand_gromacs.zip"
        with ZipFile(path, "w") as export:
            for name, text in {"ligand_gmx.top": TOP, "ligand_gmx.pdb": PDB,
                               "charmm36.ff/lig_ffbonded.itp": PARAMS,
                               "charmm36.ff/mol/unrelated.pdb": PDB, **extra}.items():
                export.writestr("nested/" + name, text)
        return path

    def dropdowns(self):
        callback = workflow.on_file_list_change
        args = {name: None for name in inspect.signature(callback).parameters}
        args.update(working_directory_path=str(self.job), ligand_structure_file_name="ligand.pdb",
                    ligand_topology_method="CGenFF")
        return callback(**args)

    def test_archive_preserves_chemistry_and_selects_a_pose(self):
        self.assertIn("saved as ligand.top", self.upload(self.archive()))
        self.assertEqual((self.job / cgenff.SOURCE).read_text(), TOP)
        archive_pose = self.job / cgenff.COORDINATES
        self.assertEqual(archive_pose.read_text(), PDB.replace("UNL", "LIG"))
        updates = self.dropdowns()
        self.assertEqual(updates[4]["value"], cgenff.COORDINATES)
        self.assertEqual(updates[6]["value"], cgenff.SOURCE)
        self.assertNotIn(cgenff.SOURCE, updates[5]["choices"])
        (self.job / "ligand.pdb").write_text("separate docked pose")
        self.assertIn("saved as ligand.top", self.upload(self.archive()))
        self.assertEqual(self.dropdowns()[4]["value"], "ligand.pdb")
        self.assertEqual((self.job / "ligand.pdb").read_text(), "separate docked pose")

        protein = '#include "charmm36.ff/forcefield.itp"\n[ system ]\nProtein\n[ molecules ]\nProtein 1\n'
        (self.job / "protein.top").write_text(protein)
        _, status = workflow.on_merge_topologies(str(self.job), "protein.top", cgenff.SOURCE,
                                                 "complex.top", "CHARMM36")
        self.assertIn("successfully", status, status)
        itp = (self.job / cgenff.MOLECULE).read_text()
        for expected in (PARAMS, "1 CT 1 LIG C1 1 0 12.011", "#ifdef POSRES_LIG",
                         "1 1 1000 1000 1000", "Other 3"):
            self.assertIn(expected, itp)
        for unwanted in ("forcefield.itp", "POSRES_WATER", "tip3p.itp", "[ system ]",
                         "[ molecules ]", "2 1 1000 1000 1000"):
            self.assertNotIn(unwanted, itp)
        self.assertIn('#include "ligand_cgenff.itp"', (self.job / "complex.top").read_text())

    def test_loose_parameters_can_follow_the_topology_without_reusing_protein_restraints(self):
        top = self.export / "export.top"
        top.write_text(TOP)
        (self.job / "posre.itp").write_text("protein restraints")
        self.assertIn("lig_ffbonded.itp", self.upload(top))
        params = self.export / "lig_ffbonded.itp"
        params.write_text(PARAMS)
        posre = self.export / "posre.itp"
        posre.write_text("[ position_restraints ]\n2 1 250 250 250\n")
        self.assertIn("saved as ligand.top", self.upload(params, posre))
        text, missing, generated = cgenff.molecule_text(self.job / cgenff.SOURCE, self.job / cgenff.COMPANIONS)
        self.assertFalse(missing)
        self.assertFalse(generated)
        self.assertIn("2 1 250 250 250", text)
        self.assertEqual((self.job / "posre.itp").read_text(), "protein restraints")
        self.assertIn("lig_ffbonded.itp", self.upload(top))

    def test_invalid_zip_preserves_the_previous_import(self):
        self.upload(self.archive())
        self.assertIn("Error uploading", self.upload(self.archive(**{"../outside.itp": "invalid"})))
        self.assertEqual((self.job / cgenff.SOURCE).read_text(), TOP)
        self.assertEqual((self.job / cgenff.COMPANIONS / "lig_ffbonded.itp").read_text(), PARAMS)

    def test_oversized_loose_topology_preserves_the_previous_import(self):
        self.upload(self.archive())
        loose = self.export / "updated.top"
        loose.write_text(TOP + "; updated parameters\n")
        with patch.object(cgenff, "MAX_EDITABLE_TEXT_BYTES", len(TOP)):
            self.assertIn("exceed the import size limit", self.upload(loose))
        self.assertEqual((self.job / cgenff.SOURCE).read_text(), TOP)

    def test_upload_preserves_an_edited_archive_pose(self):
        self.upload(self.archive())
        pose = self.job / cgenff.COORDINATES
        pose.write_text("edited docked pose")
        self.assertIn("ligand_cgenff_2.pdb", self.upload(self.archive()))
        self.assertEqual(pose.read_text(), "edited docked pose")
        self.assertEqual(self.dropdowns()[4]["value"], "ligand_cgenff_2.pdb")
