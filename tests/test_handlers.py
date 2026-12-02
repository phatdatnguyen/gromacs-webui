"""Tests for the Gradio callbacks that do not need GROMACS.

The callbacks are wrapped by path_security at import time, so these also exercise
that wrapper on the real signatures.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import textwrap
import unittest
import unittest.mock

import MDAnalysis as mda
import pandas as pd

import protein_ligand_complex_md_simulation as complex_workflow
import protein_md_simulation as workflow
import path_security
import utils
from .testing_support import WorkingDirectoryTestCase, write_structure_pdb, write_trajectory

UNK_LIGAND_PDB = textwrap.dedent("""\
    HETATM    1  C1  UNK A 901      12.345  23.456  34.567  1.00  0.00           C
    HETATM    2  O1  UNK A 901      13.345  24.456  35.567  1.00  0.00           O
    END
    """)


class WorkingDirectoryCallbackTests(WorkingDirectoryTestCase):
    def test_opening_a_directory_creates_it_and_enables_the_actions(self):
        result = workflow.on_open_working_directory("_unittest_new_job")
        created_path = workflow.PROTEIN_MD_DATA_ROOT / "_unittest_new_job"
        self.addCleanup(lambda: created_path.exists() and created_path.rmdir())

        self.assertEqual(len(result), 5)
        dropdown, path, files, clean_button, upload = result
        self.assertTrue(os.path.isdir(path))
        self.assertEqual(files, [])
        self.assertTrue(path.endswith("_unittest_new_job"))

    def test_directory_names_with_path_components_are_refused(self):
        """The callback warns and opens nothing rather than escaping ./data."""
        for value in ("../escape", "nested/job", "/absolute", "..\\escape"):
            with self.subTest(value=value):
                self.assertEqual(workflow.on_open_working_directory(value),
                                 (None, None, None, None, None))
        self.assertFalse(os.path.exists(os.path.join("data", "..", "escape")))

    def test_blank_directory_name_returns_nothing(self):
        self.assertEqual(workflow.on_open_working_directory("   "), (None, None, None, None, None))

    def test_existing_file_cannot_be_opened_as_a_job_directory(self):
        name = "_unittest_job_name_is_a_file"
        cases = (
            (workflow, workflow.PROTEIN_MD_DATA_ROOT, 5),
            (complex_workflow, complex_workflow.WORKFLOW_DATA_ROOT, 6),
        )
        for module, workflow_root, output_count in cases:
            with self.subTest(module=module.__name__):
                workflow_root.mkdir(parents=True, exist_ok=True)
                path = workflow_root / name
                path.write_text("not a directory", encoding="utf-8")
                self.addCleanup(lambda target=path: target.exists() and target.unlink())
                with unittest.mock.patch.object(module.gr, "Warning") as warning:
                    self.assertEqual(
                        module.on_open_working_directory(name),
                        (None,) * output_count)
                    warning.assert_called_once()

    def test_file_listing_hides_backups_and_zone_identifiers(self):
        for name in ("keep.gro", "#backup.gro.1#", "note.txt:Zone.Identifier"):
            with open(self.path(name), "w") as handle:
                handle.write("x")
        os.mkdir(self.path("subdir"))

        files = workflow.get_files_in_working_directory(self.working_directory_path)
        self.assertIn("keep.gro", files)
        self.assertNotIn("#backup.gro.1#", files)
        self.assertNotIn("subdir", files)
        self.assertFalse([name for name in files if name.endswith("Zone.Identifier")])

    def test_both_workflows_apply_the_same_file_visibility_rules(self):
        """Shared file filtering must not drift between the independent tabs."""
        for name in ("protein.gro", "topol.top", "FINAL_RESULTS_MMPBSA.dat",
                     "_GMXMMPBSA_COM.pdb", "_GMXMMPBSA_LIG.prmtop",
                     "#backup.gro.1#", "notes.txt:Zone.Identifier"):
            with open(self.path(name), "w") as handle:
                handle.write("x")

        listings = {module.__name__: module.get_files_in_working_directory(
            self.working_directory_path) for module in (workflow, complex_workflow)}

        self.assertEqual(*listings.values(), f"the two tabs disagree: {listings}")
        shown = next(iter(listings.values()))
        self.assertIn("FINAL_RESULTS_MMPBSA.dat", shown)
        self.assertFalse([name for name in shown if name.startswith("_GMXMMPBSA_")], shown)

    def test_missing_directory_lists_nothing(self):
        self.assertEqual(workflow.get_files_in_working_directory("data/_unittest_absent"), [])
        self.assertEqual(workflow.get_files_in_working_directory(None), [])

    def test_file_listing_is_sorted_by_name(self):
        """Every file dropdown is filtered out of this list, so its order is the UI's."""
        for name in ("zulu.gro", "alpha.top", "Bravo.mdp", "charlie.tpr"):
            with open(self.path(name), "w") as handle:
                handle.write("x")

        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                files = module.get_files_in_working_directory(self.working_directory_path)
                self.assertEqual(files, ["alpha.top", "Bravo.mdp", "charlie.tpr", "zulu.gro"])

    def test_working_directories_are_sorted_by_name(self):
        cases = (
            (workflow, workflow.PROTEIN_MD_DATA_ROOT),
            (complex_workflow, complex_workflow.WORKFLOW_DATA_ROOT),
        )
        for module, workflow_root in cases:
            workflow_root.mkdir(parents=True, exist_ok=True)
            with self.subTest(module=module.__name__), \
                    tempfile.TemporaryDirectory(
                        prefix="_unittest_picker_", dir=workflow_root
                    ) as directory:
                directories = module.get_working_directories()
                self.assertEqual(directories, sorted(directories, key=str.lower))
                self.assertIn(os.path.basename(directory), directories)


class FileActionTests(WorkingDirectoryTestCase):
    def test_deleting_a_file_refreshes_the_listing(self):
        with open(self.path("doomed.gro"), "w") as handle:
            handle.write("x")
        files = workflow.on_delete_file(self.working_directory_path, "doomed.gro")
        self.assertNotIn("doomed.gro", files)

    def test_cleaning_removes_backups_only(self):
        with open(self.path("#topol.top.1#"), "w") as handle:
            handle.write("x")
        with open(self.path("topol.top"), "w") as handle:
            handle.write("x")

        workflow.on_clean_working_directory(self.working_directory_path)
        remaining = os.listdir(self.working_directory_path)
        self.assertIn("topol.top", remaining)
        self.assertNotIn("#topol.top.1#", remaining)

    def test_text_file_round_trip(self):
        with open(self.path("notes.mdp"), "w") as handle:
            handle.write("integrator = steep\n")

        viewer, save_button = workflow.on_view_text_file(self.working_directory_path, "notes.mdp")
        self.assertIn("integrator = steep", viewer["value"])

        workflow.on_save_text_file(self.working_directory_path, "notes.mdp", "integrator = md\n")
        with open(self.path("notes.mdp")) as handle:
            self.assertEqual(handle.read(), "integrator = md\n")

    def test_text_editor_rejects_binary_and_oversized_job_files(self):
        with open(self.path("trajectory.xtc"), "wb") as handle:
            handle.write(b"binary trajectory")
        with open(self.path("huge.log"), "wb") as handle:
            handle.truncate(path_security.MAX_EDITABLE_TEXT_BYTES + 1)

        for module in (workflow, complex_workflow):
            for name, expected in (("trajectory.xtc", "not a supported"),
                                   ("huge.log", "too large")):
                with self.subTest(module=module.__name__, name=name), \
                        unittest.mock.patch.object(module.gr, "Warning") as warning:
                    viewer, save = module.on_view_text_file(
                        self.working_directory_path, name)
                self.assertIsNone(viewer)
                self.assertIsNone(save)
                self.assertIn(expected, str(warning.call_args.args[0]))

            with open(self.path("trajectory.xtc"), "rb") as handle:
                original = handle.read()
            with unittest.mock.patch.object(module.gr, "Warning") as warning:
                module.on_save_text_file(
                    self.working_directory_path, "trajectory.xtc", "corrupt")
            with open(self.path("trajectory.xtc"), "rb") as handle:
                self.assertEqual(handle.read(), original)
            self.assertIn("not a supported", str(warning.call_args.args[0]))

    def test_export_writes_a_csv_into_the_job_directory(self):
        frame = pd.DataFrame({"Time (ns)": [0.0, 0.1], "RMSD": [0.0, 1.5]})
        files, status = workflow.on_export_df(self.working_directory_path, frame, "rmsd.csv")
        self.assertIn("rmsd.csv", files)
        self.assertIn("File exported", self.plain_text(status))
        self.assertTrue(os.path.exists(self.path("rmsd.csv")))

    def test_output_role_contracts_prevent_cross_type_overwrites_and_aliases(self):
        with open(self.path("valuable.tpr"), "wb") as handle:
            handle.write(b"known-good binary run input")
        with open(self.path("input.gro"), "w") as handle:
            handle.write("known-good structure")

        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__, case="mdp-over-tpr"), \
                    self.assertRaisesRegex(ValueError, r"expected \.mdp"):
                module.on_generate_energy_minimization_mdp_file(
                    self.working_directory_path, "valuable.tpr",
                    "AMBER99SB-ILDN")
            with open(self.path("valuable.tpr"), "rb") as handle:
                self.assertEqual(handle.read(), b"known-good binary run input")

            with self.subTest(module=module.__name__, case="box-alias"), \
                    unittest.mock.patch.object(module, "run_checked_command") as run, \
                    self.assertRaisesRegex(ValueError, "cannot share"):
                module.on_generate_simulation_box(
                    self.working_directory_path, "input.gro", "input.gro",
                    "dodecahedron", 1.0, "AMBER99SB-ILDN")
            run.assert_not_called()
            with open(self.path("input.gro")) as handle:
                self.assertEqual(handle.read(), "known-good structure")

            with self.subTest(module=module.__name__, case="export-extension"), \
                    self.assertRaisesRegex(ValueError, r"expected \.csv"):
                module.on_export_df(
                    self.working_directory_path,
                    pd.DataFrame({"x": [1]}), "valuable.tpr")

    def test_upload_destination_must_remain_a_pdb(self):
        descriptor, source = tempfile.mkstemp(suffix=".pdb")
        os.close(descriptor)
        self.addCleanup(lambda: os.path.exists(source) and os.remove(source))
        with open(source, "w") as handle:
            handle.write(UNK_LIGAND_PDB)

        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__), \
                    self.assertRaisesRegex(ValueError, r"expected \.pdb"):
                module.on_upload_protein_structure_file(
                    self.working_directory_path, "valuable.tpr", source)


class AccordionAndSelectionTests(unittest.TestCase):
    def test_selecting_a_structure_opens_its_accordion(self):
        button, accordion = workflow.on_selected_structure_file_state_change("protein.gro")
        self.assertTrue(button["interactive"])
        self.assertTrue(accordion["open"])

    def test_deselecting_disables_the_button_without_closing_the_accordion(self):
        """Closing it would collapse a viewer the user is reading."""
        button, accordion = workflow.on_selected_structure_file_state_change(None)
        self.assertFalse(button["interactive"])
        self.assertNotIn("open", accordion)

    def test_text_selection_behaves_the_same_way(self):
        button, accordion = workflow.on_selected_text_file_state_change("topol.top")
        self.assertTrue(button["interactive"])
        self.assertTrue(accordion["open"])
        button, accordion = workflow.on_selected_text_file_state_change(None)
        self.assertFalse(button["interactive"])
        self.assertNotIn("open", accordion)

    def test_ion_method_switch_shows_the_matching_inputs(self):
        concentration, cation_charge, anion_charge, *counts = \
            workflow.on_add_ions_method_change("Concentration")
        self.assertTrue(concentration["visible"])
        self.assertTrue(cation_charge["visible"])
        self.assertTrue(anion_charge["visible"])
        self.assertTrue(all(not update["visible"] for update in counts))

        concentration, cation_charge, anion_charge, *counts = \
            workflow.on_add_ions_method_change("Number")
        self.assertFalse(concentration["visible"])
        self.assertTrue(cation_charge["visible"])
        self.assertTrue(anion_charge["visible"])
        self.assertTrue(all(update["visible"] for update in counts))

    def test_mdp_type_switch_renames_the_parameter_file(self):
        seed_box, file_name = workflow.on_change_mdp_type("Initial")
        # Production inherits equilibrated velocities, so neither mode asks for
        # a new random seed.
        self.assertFalse(seed_box["visible"])
        self.assertEqual(file_name, "md_initial.mdp")

        seed_box, file_name = workflow.on_change_mdp_type("Continuation")
        self.assertFalse(seed_box["visible"])
        self.assertEqual(file_name, "md_continue.mdp")

    def test_button_state_follows_the_process_state(self):
        state = utils.ProcessStateDict()
        self.assertEqual(workflow.sync_button_state(state)["value"], "Start")
        state["running"] = True
        self.assertEqual(workflow.sync_button_state(state)["value"], "Stop")


class AsyncProcessHandlerTests(WorkingDirectoryTestCase):
    class FakeProcess:
        def __init__(self, returncode=None):
            self.returncode = returncode

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    def test_timer_publishes_completion_status_and_refreshes_files(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                output_name = f"{module.__name__}.gro"
                with open(self.path(output_name), "w") as handle:
                    handle.write("finished")
                state = utils.ProcessStateDict()
                proc = self.FakeProcess(0)
                key = utils.get_process_job_key(self.working_directory_path, "nvt")
                utils.set_process_running(state, proc, key, "NVT equilibration",
                                          self.working_directory_path)

                files, status, button = module.sync_process_state(
                    self.working_directory_path, state)

                self.assertIn(output_name, files)
                self.assertIn("NVT equilibration completed successfully", status)
                self.assertEqual(button["value"], "Start")
                self.assertEqual(state["returncode"], 0)

    def test_initial_and_continuation_cannot_write_the_same_prefix_together(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                for name in ("md.tpr", "md.cpt"):
                    with open(self.path(name), "wb") as handle:
                        handle.write(b"test")
                initial_state = utils.ProcessStateDict()
                continuation_state = utils.ProcessStateDict()
                proc = self.FakeProcess(None)
                key = utils.get_process_job_key(self.working_directory_path, "md")
                self.addCleanup(utils.release_process_job, key, proc)

                preflight_name = (
                    "require_classical_tpr" if module is workflow
                    else "resolve_nnpot_launch_state")
                with unittest.mock.patch.object(module, "subprocess") as fake_subprocess, \
                        unittest.mock.patch.object(
                            module, preflight_name,
                            return_value=False), \
                        unittest.mock.patch.object(module, "threading"):
                    fake_subprocess.Popen.return_value = proc
                    if module is workflow:
                        module.on_run_prod_md(
                            self.working_directory_path, "md.tpr", 1, 1,
                            False, initial_state)
                        result = module.on_continue_prod_md(
                            self.working_directory_path, "md.tpr", "md.cpt", 1,
                            1, False, continuation_state)
                    else:
                        module.on_run_prod_md(
                            self.working_directory_path, "md.tpr", 1, 1,
                            False, False, initial_state)
                        result = module.on_continue_prod_md(
                            self.working_directory_path, "md.tpr", "md.cpt", 1,
                            1, False, False, continuation_state)
                    _, status, returned_state, button = result

                fake_subprocess.Popen.assert_called_once()
                self.assertIs(returned_state["proc"], proc)
                self.assertTrue(returned_state["running"])
                self.assertEqual(button["value"], "Stop")
                self.assertIn("already running", self.plain_text(status))
                utils.clear_process_state(initial_state)
                utils.clear_process_state(continuation_state)
                utils.release_process_job(key, proc)


class MdpCallbackTests(WorkingDirectoryTestCase):
    def test_each_generator_writes_its_file_and_lists_it(self):
        cases = (
            (workflow.on_generate_ions_mdp_file, ("ions.mdp", "CHARMM36"), "ions.mdp"),
            (workflow.on_generate_energy_minimization_mdp_file, ("em.mdp", "CHARMM36"), "em.mdp"),
        )
        for callback, extra, expected in cases:
            with self.subTest(callback=callback.__name__):
                files, status = callback(self.working_directory_path, *extra)
                self.assertIn(expected, files)
                self.assertIn("successfully", self.plain_text(status))
                with open(self.path(expected)) as handle:
                    self.assertIn("force-switch", handle.read())

    def test_nvt_mdp_callback_passes_the_temperature_through(self):
        files, _ = workflow.on_generate_nvt_equilibration_mdp_file(
            self.working_directory_path, 100, 0.002, 305, "nvt.mdp", "AMBER99SB-ILDN")
        self.assertIn("nvt.mdp", files)
        with open(self.path("nvt.mdp")) as handle:
            content = handle.read()
        self.assertIn("ref_t       = 305", content)
        self.assertIn("gen_temp    = 305", content)
        self.assertIn("-DPOSRES", content)

    def test_nvt_mdp_callbacks_forward_explicit_random_seed(self):
        for index, module in enumerate((workflow, complex_workflow)):
            file_name = f"nvt_seed_{index}.mdp"
            with self.subTest(module=module.__name__):
                files, status = module.on_generate_nvt_equilibration_mdp_file(
                    self.working_directory_path, 100, 0.002, 305,
                    file_name, "AMBER99SB-ILDN", 314159)

                self.assertIn(file_name, files)
                self.assertIn("successfully", self.plain_text(status))
                with open(self.path(file_name)) as handle:
                    self.assertIn("gen_seed    = 314159", handle.read())

    def test_nvt_mdp_callbacks_reject_invalid_random_seed_without_writing(self):
        for module in (workflow, complex_workflow):
            for value in (-2, 2_147_483_648, 1.5, True, float("nan")):
                file_name = f"invalid_seed_{module.__name__}.mdp"
                with self.subTest(module=module.__name__, value=value):
                    files, status = module.on_generate_nvt_equilibration_mdp_file(
                        self.working_directory_path, 100, 0.002, 305,
                        file_name, "AMBER99SB-ILDN", value)

                    self.assertNotIn(file_name, files)
                    self.assertFalse(os.path.exists(self.path(file_name)))
                    self.assertIn("random seed", self.plain_text(status).lower())

    def test_mdp_generators_reject_timesteps_that_need_hmr(self):
        cases = (
            (workflow, "on_generate_nvt_equilibration_mdp_file",
             (100, 0.003, 300, "unsafe_nvt.mdp", "AMBER99SB-ILDN")),
            (workflow, "on_generate_npt_equilibration_mdp_file",
             (100, 0.003, 300, 1.0, "unsafe_npt.mdp", "AMBER99SB-ILDN")),
            (workflow, "on_generate_prod_md_mdp_file",
             (1, 0.003, 300, 1.0, "Initial", 0, "unsafe_md.mdp",
              "AMBER99SB-ILDN")),
            (complex_workflow, "on_generate_nvt_equilibration_mdp_file",
             (100, 0.003, 300, "unsafe_complex_nvt.mdp", "AMBER99SB-ILDN")),
            (complex_workflow, "on_generate_npt_equilibration_mdp_file",
             (100, 0.003, 300, 1.0, "unsafe_complex_npt.mdp", "AMBER99SB-ILDN")),
            (complex_workflow, "on_generate_prod_md_mdp_file",
             (1, 0.003, 300, 1.0, "Initial", 0, "unsafe_complex_md.mdp",
              False, "ani2x", "Protein_LIG", "AMBER99SB-ILDN")),
        )
        for module, handler_name, arguments in cases:
            with self.subTest(module=module.__name__, handler=handler_name):
                files, status = getattr(module, handler_name)(
                    self.working_directory_path, *arguments)
                self.assertIn("0.002 ps", self.plain_text(status))
                self.assertIn("HMR", self.plain_text(status))
                expected = next(arg for arg in arguments
                                if isinstance(arg, str) and arg.startswith("unsafe"))
                self.assertNotIn(expected, files)


class WorkflowSafetyContractTests(WorkingDirectoryTestCase):
    GROMPP_HANDLERS = (
        "on_generate_ions_tpr_file",
        "on_generate_energy_minimization_tpr_file",
        "on_generate_nvt_equilibration_tpr_file",
        "on_generate_npt_equilibration_tpr_file",
        "on_generate_prod_md_tpr_file",
    )

    @staticmethod
    def tpr_arguments(max_warnings=0, force_field=None):
        arguments = ["input.gro", "topol.top", "step.mdp", "step.tpr",
                     max_warnings]
        if force_field is not None:
            arguments.append(force_field)
        return tuple(arguments)

    def test_nonzero_maxwarn_is_never_reported_as_green_success(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "amber99sb-ildn.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "rlist = 1.0\nrvdw = 1.0\nrcoulomb = 1.0\n"
                "DispCorr = EnerPres\ncoulombtype = PME\n"
                "cutoff-scheme = Verlet\n")
        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(module, "run_checked_command"):
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(max_warnings=2))
                self.assertIn("color:orange", status)
                self.assertIn("Expert override", self.plain_text(status))
                self.assertIn("2 warning", self.plain_text(status))

    def test_amber_dispcorr_no_reaches_every_grompp_handler_with_warning(self):
        """Both workflows report the effect of disabling the correction."""
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "amber99sb-ildn.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "integrator = steep\ncutoff-scheme = Verlet\n"
                "rlist = 1.0\nrvdw = 1.0\nrcoulomb = 1.0\n"
                "coulombtype = PME\nDispCorr = no\n")

        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(
                            module, "run_checked_command") as run:
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(
                            max_warnings=0, force_field="AMBER99SB-ILDN"))

                run.assert_called_once()
                self.assertIn("color:orange", status)
                plain_status = self.plain_text(status)
                self.assertIn("generated successfully", plain_status)
                self.assertIn("DispCorr=no", plain_status)
                self.assertIn("energy and virial", plain_status)

    def test_protein_production_rejects_an_nnpot_mdp_before_grompp(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "amber99sb-ildn.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "integrator = md\ndt = 0.001\ncutoff-scheme = Verlet\n"
                "rlist = 1.0\nrvdw = 1.0\nrcoulomb = 1.0\n"
                "coulombtype = PME\nDispCorr = EnerPres\n"
                "nnpot-active = true\n")

        with unittest.mock.patch.object(
                workflow, "run_checked_command") as run:
            _, status = workflow.on_generate_prod_md_tpr_file(
                self.working_directory_path, "input.gro", "topol.top",
                "step.mdp", "step.tpr", 0, "AMBER99SB-ILDN")

        run.assert_not_called()
        self.assertIn("color:red", status)
        plain_status = self.plain_text(status)
        self.assertIn("only in the Protein-Ligand Complex workflow", plain_status)
        self.assertNotIn("step.tpr", workflow.get_files_in_working_directory(
            self.working_directory_path))

    def test_ion_grompp_accepts_the_normal_charge_warning_with_default_value(self):
        """Ion placement necessarily preprocesses the still-charged system."""
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "amber99sb-ildn.ff/forcefield.itp"\n')
        with open(self.path("ions.mdp"), "w") as handle:
            handle.write(
                "integrator = steep\ncutoff-scheme = Verlet\n"
                "rlist = 1.0\nrvdw = 1.0\nrcoulomb = 1.0\n"
                "coulombtype = PME\nDispCorr = EnerPres\n")

        net_charge_warning = """WARNING 1 [file topol.top, line 10]:
  You are using Ewald electrostatics in a system with net charge.

There was 1 WARNING
"""
        for module in (workflow, complex_workflow):
            commands = []

            def charged_system_succeeds(command, cwd):
                commands.append(command)
                self.assertEqual(
                    command[command.index("-maxwarn") + 1], "5")
                with open(command[command.index("-o") + 1], "w") as handle:
                    handle.write("ion input")
                with open(command[command.index("-po") + 1], "w") as handle:
                    handle.write("processed mdp")
                return subprocess.CompletedProcess(
                    command, 0, stdout="", stderr=net_charge_warning)

            with self.subTest(module=module.__name__), \
                    unittest.mock.patch.object(
                        module, "run_checked_command",
                        side_effect=charged_system_succeeds):
                _, status = module.on_generate_ions_tpr_file(
                    self.working_directory_path, "input.gro", "topol.top",
                    "ions.mdp", "ions.tpr", 5)

            self.assertEqual(len(commands), 1)
            self.assertIn("generated successfully", self.plain_text(status))
            self.assertIn("color:orange", status)
            self.assertIn("up to 5 warning", self.plain_text(status))

    def _write_gromos_grompp_inputs(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "gromos54a7.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "integrator = steep\ncutoff-scheme = Verlet\n"
                "rlist = 1.4\nrvdw = 1.4\nrcoulomb = 1.4\n"
                "coulombtype = PME\nDispCorr = no\n")

    def test_only_the_known_gromos_warning_gets_a_scoped_allowance(self):
        self._write_gromos_grompp_inputs()
        warning = """WARNING 1 [file topol.top, line 2]:
  The GROMOS force fields have been parametrized with a physically incorrect
  multiple-time-stepping scheme for a twin-range cut-off. When used with a
  single-range cut-off, physical properties might differ.

There was 1 WARNING
"""
        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                commands = []

                def succeed(command, cwd):
                    commands.append(command)
                    with open(command[command.index("-o") + 1], "w") as handle:
                        handle.write("new tpr")
                    with open(command[command.index("-po") + 1], "w") as handle:
                        handle.write("processed mdp")
                    return subprocess.CompletedProcess(
                        command, 0, stdout="", stderr=warning)

                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(
                            module, "run_checked_command", side_effect=succeed):
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(force_field="GROMOS54A7"))

                self.assertIn("color:orange", status)
                self.assertIn("historical twin-range", self.plain_text(status))
                self.assertEqual(
                    commands[0][commands[0].index("-maxwarn") + 1], "1")
                self.assertIn(".grompp_stage_", commands[0][commands[0].index("-o") + 1])
                with open(self.path("step.tpr")) as handle:
                    self.assertEqual(handle.read(), "new tpr")

    def test_an_unrelated_gromos_warning_preserves_the_previous_tpr(self):
        self._write_gromos_grompp_inputs()
        with open(self.path("step.tpr"), "w") as handle:
            handle.write("known-good tpr")

        unrelated = """WARNING 1 [file topol.top, line 7]:
  Atom names do not match and this is not the reviewed warning.

There was 1 WARNING
"""

        def succeed_with_wrong_warning(command, cwd):
            with open(command[command.index("-o") + 1], "w") as handle:
                handle.write("unsafe replacement")
            with open(command[command.index("-po") + 1], "w") as handle:
                handle.write("processed mdp")
            return subprocess.CompletedProcess(
                command, 0, stdout="", stderr=unrelated)

        with unittest.mock.patch.object(
                workflow, "run_checked_command",
                side_effect=succeed_with_wrong_warning):
            _, status = workflow.on_generate_energy_minimization_tpr_file(
                self.working_directory_path, "input.gro", "topol.top",
                "step.mdp", "step.tpr", 0, "GROMOS54A7")

        self.assertIn("not covered", self.plain_text(status))
        with open(self.path("step.tpr")) as handle:
            self.assertEqual(handle.read(), "known-good tpr")

    def test_maxwarn_never_silently_truncates_or_accepts_nonfinite_values(self):
        invalid_values = (True, -1, 1.5, 11, float("nan"), float("inf"), "2")
        for module in (workflow, complex_workflow):
            for value in invalid_values:
                with self.subTest(module=module.__name__, value=value), \
                        self.assertRaisesRegex(ValueError, "integer from 0 to 10"):
                    module._normalise_max_warnings(value)
            self.assertEqual(module._normalise_max_warnings(0), 0)
            self.assertEqual(module._normalise_max_warnings(10.0), 10)

    def test_nonfinite_box_padding_is_rejected_before_gromacs_runs(self):
        for module in (workflow, complex_workflow):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(module=module.__name__, value=value), \
                        unittest.mock.patch.object(module, "run_checked_command") as run:
                    _, status = module.on_generate_simulation_box(
                        self.working_directory_path, "input.gro", "box.gro",
                        "dodecahedron", value, "AMBER99SB-ILDN")
                run.assert_not_called()
                self.assertIn("finite number", self.plain_text(status))

                with self.assertRaisesRegex(ValueError, "finite number"):
                    module.on_force_field_change_for_box("AMBER99SB-ILDN", value)

    def test_every_tpr_handler_blocks_an_mdp_incompatible_with_topology(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "charmm36.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "rlist = 1.0\nrvdw = 1.0\nrcoulomb = 1.0\n"
                "DispCorr = EnerPres\n")
        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(module, "run_checked_command") as run:
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(force_field=None))
                run.assert_not_called()
                plain_status = self.plain_text(status)
                self.assertIn("MDP 'step.mdp' is incompatible", plain_status)
                self.assertIn("CHARMM", plain_status)

    def test_custom_force_field_success_carries_an_expert_warning(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "my-lab-force-field.ff/forcefield.itp"\n')
        with open(self.path("step.mdp"), "w") as handle:
            handle.write(
                "integrator = md\ndt = 0.002\nrlist = 0.9\nrvdw = 0.9\n"
                "rcoulomb = 0.9\ncutoff-scheme = Verlet\n")
        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(module, "run_checked_command"):
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(force_field=None))
                self.assertIn("color:orange", status)
                plain_status = self.plain_text(status)
                self.assertIn("Custom force field 'my-lab-force-field'", plain_status)
                self.assertIn("you are responsible", plain_status)

    def test_every_tpr_handler_blocks_a_topology_from_another_force_family(self):
        with open(self.path("topol.top"), "w") as handle:
            handle.write('#include "charmm36.ff/forcefield.itp"\n')
        for module in (workflow, complex_workflow):
            for handler_name in self.GROMPP_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name), \
                        unittest.mock.patch.object(module, "run_checked_command") as run:
                    _, status = getattr(module, handler_name)(
                        self.working_directory_path,
                        *self.tpr_arguments(force_field="AMBER99SB-ILDN"))
                run.assert_not_called()
                self.assertIn("does not match", self.plain_text(status))

    def test_box_padding_floor_depends_on_force_field_family(self):
        cases = (("GROMOS54A7", 1.3, "1.4"),
                 ("CHARMM36", 1.1, "1.2"),
                 ("AMBER99SB-ILDN", 0.9, "1.0"))
        for module in (workflow, complex_workflow):
            for force_field, distance, expected in cases:
                with self.subTest(module=module.__name__, force_field=force_field), \
                        unittest.mock.patch.object(module, "run_checked_command") as run:
                    _, status = module.on_generate_simulation_box(
                        self.working_directory_path, "input.gro", "box.gro",
                        "dodecahedron", distance, force_field)
                run.assert_not_called()
                self.assertIn(expected + " nm", self.plain_text(status))

    def test_water_site_mapping_and_existing_topology_are_both_validated(self):
        expected = {
            "TIP3P": "spc216.gro", "SPCE": "spc216.gro",
            "OPC3": "spc216.gro", "TIP4P": "tip4p.gro",
            "TIP4P-Ew": "tip4p.gro", "OPC": "tip4p.gro",
            "TIP5P": "tip5p.gro",
        }
        for module in (workflow, complex_workflow):
            for model, coordinates in expected.items():
                with self.subTest(module=module.__name__, model=model):
                    self.assertEqual(
                        module._solvent_configuration_for_water_model(model),
                        coordinates)

            with open(self.path("old.top"), "w") as handle:
                handle.write('#include "amber99sb-ildn.ff/tip4p.itp"\n')
            with unittest.mock.patch.object(module, "run_checked_command") as run:
                _, status = module.on_solvate_protein(
                    self.working_directory_path, "box.gro", "solvated.gro",
                    "old.top", "solvated.top", "spc216.gro", "TIP3P")
            run.assert_not_called()
            self.assertIn("contains TIP4P", self.plain_text(status))

    def test_force_field_change_filters_water_models_and_updates_geometry(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                box, water, solvent = module.on_force_field_change(
                    "GROMOS54A7", 1.0, "TIP3P")
                self.assertEqual(box["minimum"], 1.4)
                self.assertEqual(box["value"], 1.4)
                self.assertEqual(water["choices"], ["NONE", "SPC", "SPCE"])
                self.assertEqual(water["value"], "SPC")
                self.assertEqual(solvent["value"], "spc216.gro")

                _, amber19_water, amber19_solvent = module.on_force_field_change(
                    "AMBER19SB", 1.0, "TIP3P")
                self.assertEqual(amber19_water["value"], "OPC")
                self.assertEqual(amber19_solvent["value"], "tip4p.gro")

                _, opls_water, opls_solvent = module.on_force_field_change(
                    "OPLSAA", 1.0, "TIP3P")
                self.assertEqual(opls_water["value"], "TIP4P")
                self.assertEqual(opls_solvent["value"], "tip4p.gro")

                _, preserved_water, _ = module.on_force_field_change(
                    "OPLSAA", 1.0, "SPCE")
                self.assertEqual(preserved_water["value"], "SPCE")

                _, custom_water, _ = module.on_force_field_change(
                    "my-custom-ff", 1.0, "OPC")
                custom_values = [module._water_choice_value(choice)
                                 for choice in custom_water["choices"]]
                self.assertIn("OPC", custom_values)
                self.assertIn("TIPS3P", custom_values)

    def test_topology_generation_rejects_unsupported_bundled_water_model(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__), \
                    unittest.mock.patch.object(module, "run_checked_command") as run:
                _, status = module.on_generate_protein_topology(
                    self.working_directory_path, "protein.pdb", "protein.gro",
                    "topol.top", "GROMOS54A7", "TIP3P",
                    module.DEFAULT_TERMINUS_CHOICE,
                    module.DEFAULT_TERMINUS_CHOICE)
            run.assert_not_called()
            plain_status = self.plain_text(status)
            self.assertIn("not supported", plain_status)
            self.assertIn("GROMOS54A7", plain_status)

    def test_complex_merge_dropdowns_keep_gro_top_and_itp_contracts_separate(self):
        for name in ("protein.pdb", "protein.gro", "ligand.gro",
                     "system.top", "ligand.itp"):
            with open(self.path(name), "w") as handle:
                handle.write("x")
        import inspect
        values = {name: "unused.txt" for name in inspect.signature(
            complex_workflow.on_file_list_change).parameters}
        values["working_directory_path"] = self.working_directory_path
        updates = complex_workflow.on_file_list_change(**values)

        self.assertEqual(sorted(updates[3]["choices"]), ["ligand.gro", "protein.gro"])
        self.assertEqual(sorted(updates[4]["choices"]), ["ligand.gro", "protein.gro"])
        self.assertEqual(updates[5]["choices"], ["system.top"])
        self.assertEqual(updates[6]["choices"], ["ligand.itp"])

    def test_acpype_gaff_is_blocked_with_non_amber_protein_force_fields(self):
        with unittest.mock.patch.object(
                complex_workflow, "run_checked_command") as run:
            _, status = complex_workflow.on_generate_ligand_topology(
                self.working_directory_path, "ligand.pdb", "ligand", 0,
                "bcc", "gaff2", "CHARMM36")
        run.assert_not_called()
        self.assertIn("AMBER-family", self.plain_text(status))
        self.assertIn("CHARMM36", self.plain_text(status))

    def test_merge_blocks_gaff_but_allows_an_unrelated_ligand_itp(self):
        with open(self.path("protein.top"), "w") as handle:
            handle.write('#include "charmm36.ff/forcefield.itp"\n')
        with open(self.path("ligand.itp"), "w") as handle:
            handle.write("; generated by CGenFF\n[ moleculetype ]\nLIG 3\n")

        with unittest.mock.patch.object(
                complex_workflow, "merge_protein_ligand_topologies") as merge:
            _, status = complex_workflow.on_merge_topologies(
                self.working_directory_path, "protein.top", "ligand.itp",
                "complex.top", "CHARMM36")
        merge.assert_called_once()
        self.assertIn("successfully", self.plain_text(status))

        with open(self.path("ligand.itp"), "w") as handle:
            handle.write("; generated by ACPYPE using GAFF2\n[ moleculetype ]\nLIG 3\n")
        with unittest.mock.patch.object(
                complex_workflow, "merge_protein_ligand_topologies") as merge:
            _, status = complex_workflow.on_merge_topologies(
                self.working_directory_path, "protein.top", "ligand.itp",
                "complex.top", "CHARMM36")
        merge.assert_not_called()
        self.assertIn("AMBER-family", self.plain_text(status))

    def test_merge_handlers_reject_wrong_file_contracts(self):
        with unittest.mock.patch.object(
                complex_workflow, "merge_protein_ligand_structures") as merge:
            with self.assertRaisesRegex(ValueError, r"expected \.gro"):
                complex_workflow.on_merge_structures(
                    self.working_directory_path, "protein.pdb", "ligand.gro",
                    "complex.gro")
        merge.assert_not_called()

        with unittest.mock.patch.object(
                complex_workflow, "merge_protein_ligand_topologies") as merge:
            with self.assertRaisesRegex(ValueError, r"expected \.top"):
                complex_workflow.on_merge_topologies(
                    self.working_directory_path, "protein.itp", "ligand.top",
                    "complex.top", "AMBER99SB-ILDN")
        merge.assert_not_called()

    def test_merge_handlers_validate_the_selected_ligand_pair(self):
        protein_gro = textwrap.dedent("""\
            Protein
                1
                1ALA     CA    1   1.000   1.000   1.000
               5.00000   5.00000   5.00000
            """)
        ligand_gro = textwrap.dedent("""\
            Ligand
                1
                1LIG     C1    1   1.300   1.300   1.300
               1.00000   1.00000   1.00000
            """)
        ligand_itp = textwrap.dedent("""\
            [ moleculetype ]
            ligand 3
            [ atoms ]
            1 c3 1 LIG C1 1 0.0 12.011
            """)
        for name, content in (
                ("protein.gro", protein_gro),
                ("first_GMX.gro", ligand_gro),
                ("second_GMX.itp", ligand_itp)):
            with open(self.path(name), "w") as handle:
                handle.write(content)

        files, status = complex_workflow.on_merge_structures(
            self.working_directory_path, "protein.gro", "first_GMX.gro",
            "complex.gro", "second_GMX.itp")

        self.assertNotIn("complex.gro", files)
        self.assertIn("different ACPYPE output sets", self.plain_text(status))

    def test_far_ligand_merge_returns_an_orange_coordinate_frame_warning(self):
        files_to_write = {
            "protein.gro": textwrap.dedent("""\
                Protein
                    1
                    1ALA     CA    1   1.000   1.000   1.000
                   5.00000   5.00000   5.00000
                """),
            "ligand_GMX.gro": textwrap.dedent("""\
                Ligand
                    1
                    1LIG     C1    1  20.000  20.000  20.000
                   1.00000   1.00000   1.00000
                """),
            "ligand_GMX.itp": textwrap.dedent("""\
                [ moleculetype ]
                ligand 3
                [ atoms ]
                1 c3 1 LIG C1 1 0.0 12.011
                """),
        }
        for name, content in files_to_write.items():
            with open(self.path(name), "w") as handle:
                handle.write(content)

        files, status = complex_workflow.on_merge_structures(
            self.working_directory_path, "protein.gro", "ligand_GMX.gro",
            "complex.gro", "ligand_GMX.itp")

        self.assertIn("complex.gro", files)
        self.assertIn("color:orange", status)
        self.assertIn("same coordinate frame", self.plain_text(status))


class ShippedSafetyDefaultsTests(unittest.TestCase):
    def test_timestep_and_maxwarn_components_ship_with_configured_defaults(self):
        import gradio as gr
        import webui

        blocks = list(webui.blocks.blocks.values())
        time_steps = [block for block in blocks if isinstance(block, gr.Slider)
                      and str(getattr(block, "label", "")).startswith("Time Step")]
        self.assertEqual(len(time_steps), 6)
        for slider in time_steps:
            self.assertLessEqual(slider.maximum, 0.002)
            self.assertLessEqual(slider.value, 0.002)
            self.assertIn("no HMR", slider.label)

        maxwarn = [block for block in blocks if isinstance(block, gr.Slider)
                   and str(getattr(block, "label", "")).startswith("Max Warnings")]
        self.assertEqual(len(maxwarn), 2)
        for slider in maxwarn:
            self.assertEqual(slider.value, 5)
            self.assertIn("dangerous", slider.label)

    def test_force_field_is_wired_into_every_tpr_and_box_handler(self):
        import webui

        expected = {
            "on_generate_ions_tpr_file",
            "on_generate_energy_minimization_tpr_file",
            "on_generate_nvt_equilibration_tpr_file",
            "on_generate_npt_equilibration_tpr_file",
            "on_generate_prod_md_tpr_file",
            "on_generate_simulation_box",
        }
        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        found = []
        for handler in handlers:
            if getattr(handler.fn, "__name__", "") not in expected:
                continue
            found.append((handler.fn.__module__, handler.fn.__name__))
            self.assertIn(
                "Force Field",
                [getattr(component, "label", None)
                 for component in handler.inputs],
            )
        self.assertEqual(len(found), len(expected) * 2)

    def test_add_ions_is_wired_to_the_max_warnings_slider(self):
        import webui

        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        found = []
        for handler in handlers:
            if getattr(handler.fn, "__name__", "") != "on_add_ions":
                continue
            found.append(handler.fn.__module__)
            maxwarn_inputs = [
                component for component in handler.inputs
                if str(getattr(component, "label", "")).startswith("Max Warnings")
            ]
            self.assertEqual(len(maxwarn_inputs), 1)
            self.assertEqual(maxwarn_inputs[0].value, 5)
        self.assertEqual(len(found), 2)

    def test_nvt_random_seed_sliders_ship_with_and_forward_minus_one(self):
        import gradio as gr
        import webui

        sliders = [
            block for block in webui.blocks.blocks.values()
            if isinstance(block, gr.Slider)
            and "random seed" in str(getattr(block, "label", "")).lower()
        ]
        self.assertEqual(len(sliders), 2)
        for slider in sliders:
            self.assertEqual(slider.minimum, -1)
            self.assertEqual(slider.maximum, 2_147_483_647)
            self.assertEqual(slider.value, -1)
            self.assertEqual(slider.step, 1)
            self.assertEqual(slider.precision, 0)

        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        found = []
        for handler in handlers:
            if getattr(handler.fn, "__name__", "") != \
                    "on_generate_nvt_equilibration_mdp_file":
                continue
            found.append(handler.fn.__module__)
            self.assertTrue(any(handler.inputs[-1] is slider
                                for slider in sliders))
            self.assertEqual(handler.inputs[-1].value, -1)
        self.assertCountEqual(
            found, [workflow.__name__, complex_workflow.__name__])

    def test_ion_charge_controls_are_visible_in_default_concentration_mode(self):
        import gradio as gr
        import webui

        charge_sliders = [
            block for block in webui.blocks.blocks.values()
            if isinstance(block, gr.Slider)
            and getattr(block, "label", None) in ("Cation Charge", "Anion Charge")
        ]
        self.assertEqual(len(charge_sliders), 4)
        self.assertTrue(all(slider.visible for slider in charge_sliders))


class TrajectoryViewerCallbackTests(WorkingDirectoryTestCase):
    def test_viewing_a_trajectory_returns_an_iframe_and_a_species_legend(self):
        structure = write_structure_pdb(self.path("system.pdb"), n_residues=3, ions={"NA": 2})
        write_trajectory(structure, self.path("traj.xtc"), n_frames=6)

        html, status = workflow.on_view_trajectory(self.working_directory_path, "system.pdb",
                                                   "traj.xtc", "Protein + Ligand + Ions", 200)
        self.assertIn("<iframe", html)
        match = re.search(r'/static/([^"?]+)_view\.html', html)
        self.assertIsNotNone(match)
        static_basename = match.group(1)
        text = self.plain_text(status)
        self.assertIn("Showing 6 of 6 frames", text)
        self.assertIn("NA 2", text)
        self.assertTrue(os.path.exists(utils.STATIC_ROOT / f"{static_basename}_view.html"))

    def test_missing_selection_warns_instead_of_raising(self):
        self.assertEqual(workflow.on_view_trajectory(self.working_directory_path, None, None,
                                                     "Protein", 200), (None, None))

    def test_unreadable_pair_reports_an_error_status(self):
        write_structure_pdb(self.path("system.pdb"), n_residues=2)
        with open(self.path("broken.xtc"), "wb") as handle:
            handle.write(b"not really an xtc")

        html, status = workflow.on_view_trajectory(self.working_directory_path, "system.pdb",
                                                   "broken.xtc", "Protein", 200)
        self.assertIsNone(html)
        self.assertIn("Error", self.plain_text(status))

    def test_the_two_tabs_write_to_different_static_files(self):
        structure = write_structure_pdb(self.path("system.pdb"), n_residues=3)
        write_trajectory(structure, self.path("traj.xtc"), n_frames=3)

        protein_html, _ = workflow.on_view_trajectory(
            self.working_directory_path, "system.pdb", "traj.xtc", "Protein", 200)
        complex_html, _ = complex_workflow.on_view_trajectory(
            self.working_directory_path, "system.pdb", "traj.xtc", "Protein", 200)
        protein_basename = re.search(
            r'/static/([^"?]+)_view\.html', protein_html).group(1)
        complex_basename = re.search(
            r'/static/([^"?]+)_view\.html', complex_html).group(1)
        self.assertNotEqual(protein_basename, complex_basename)
        self.assertTrue(os.path.exists(utils.STATIC_ROOT / f"{protein_basename}.xtc"))
        self.assertTrue(os.path.exists(utils.STATIC_ROOT / f"{complex_basename}.xtc"))


class FileListChangeTests(WorkingDirectoryTestCase):
    def arguments(self, count):
        # path_security rejects an empty file name, so use a harmless placeholder
        return ["unused.txt"] * count

    def test_dropdowns_point_at_the_files_each_step_produces(self):
        for name in ("protein.pdb", "protein.gro", "topology.top", "em.mdp", "em.tpr", "md.xtc"):
            with open(self.path(name), "w") as handle:
                handle.write("x")

        import inspect
        parameters = inspect.signature(workflow.on_file_list_change).parameters
        values = {name: "unused.txt" for name in parameters}
        values["working_directory_path"] = self.working_directory_path
        values["protein_structure_file_name"] = "protein.pdb"
        values["topology_output_file_name"] = "protein.gro"
        values["topology_output_topology_file_name"] = "topology.top"

        result = workflow.on_file_list_change(**values)

        table = result[0]
        self.assertEqual(sorted(table["File"]), sorted(os.listdir(self.working_directory_path)))
        # first dropdown is the topology input, which should follow the uploaded pdb
        self.assertEqual(result[1]["value"], "protein.pdb")
        # the box input follows pdb2gmx's output structure
        self.assertEqual(result[2]["value"], "protein.gro")

    def test_the_results_dropdown_offers_only_the_canonical_mmpbsa_summary(self):
        """Arbitrary .dat files have no guaranteed companion CSV/decomposition."""
        for name in ("FINAL_RESULTS_MMPBSA.dat", "older_run.dat", "notes.txt"):
            with open(self.path(name), "w") as handle:
                handle.write("x")

        import inspect
        parameters = inspect.signature(complex_workflow.on_file_list_change).parameters
        values = {name: "unused.txt" for name in parameters}
        values["working_directory_path"] = self.working_directory_path

        results = complex_workflow.on_file_list_change(**values)[-1]
        self.assertEqual(results["choices"], ["FINAL_RESULTS_MMPBSA.dat"])
        self.assertEqual(results["value"], "FINAL_RESULTS_MMPBSA.dat")

    def test_a_canonical_legacy_summary_remains_loadable_from_the_dropdown(self):
        legacy = self.path("mmpbsa")
        os.mkdir(legacy)
        with open(os.path.join(legacy, "FINAL_RESULTS_MMPBSA.dat"), "w") as handle:
            handle.write("legacy")
        with open(self.path("unrelated.dat"), "w") as handle:
            handle.write("other")

        import inspect
        parameters = inspect.signature(complex_workflow.on_file_list_change).parameters
        values = {name: "unused.txt" for name in parameters}
        values["working_directory_path"] = self.working_directory_path
        results = complex_workflow.on_file_list_change(**values)[-1]

        self.assertEqual(results["choices"], ["FINAL_RESULTS_MMPBSA.dat"])
        self.assertEqual(results["value"], "FINAL_RESULTS_MMPBSA.dat")

    def test_every_dropdown_is_offered_files_of_its_own_kind(self):
        """Order, not just count.

        The return tuple and the .change() outputs list are matched positionally,
        so inserting an update in the wrong place silently feeds every later
        dropdown its neighbour's files. The count test cannot see that: the
        lengths still agree. This checks each component against what its label
        says it wants.
        """
        import gradio as gr
        import webui

        expected = {
            "Structure File Name": (".pdb", ".gro"),
            "Input Topology File Name": (".top",),
            "Parameter File Name": (".mdp",),
            "Run Input File Name": (".tpr",),
            "Run Input File Name (.tpr)": (".tpr",),
            "Checkpoint File Name": (".cpt",),
            "Input Trajectory File Name": (".xtc", ".trr"),
            "Protein Structure File Name": (".gro",),
            "Ligand Structure File Name": (".gro",),
            "Protein Topology File Name": (".top",),
            "Ligand Topology File Name": (".itp",),
            "Results File Name": (".dat",),
        }
        for name in ("protein.pdb", "protein.gro", "topol.top", "ligand.itp", "em.mdp",
                     "md.tpr", "md.cpt", "md.xtc", "md.trr", "FINAL_RESULTS_MMPBSA.dat"):
            with open(self.path(name), "w") as handle:
                handle.write("x")

        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        checked = 0
        for handler in handlers:
            if getattr(handler.fn, "__name__", "") != "on_file_list_change":
                continue
            import inspect
            required = len(inspect.signature(handler.fn).parameters)
            returned = handler.fn(self.working_directory_path, *self.arguments(required - 1))

            for component, update in zip(handler.outputs, returned):
                if not isinstance(component, gr.Dropdown):
                    continue
                suffixes = expected.get(component.label)
                if suffixes is None:
                    continue
                for choice in update["choices"]:
                    name = choice[1] if isinstance(choice, (list, tuple)) else choice
                    with self.subTest(label=component.label, choice=name):
                        self.assertTrue(name.endswith(suffixes),
                                        f"{component.label!r} was offered {name!r}")
                    checked += 1

        self.assertGreater(checked, 40, "expected to check many dropdown choices")

    def test_return_count_matches_the_wired_outputs(self):
        """A mismatch here breaks every file refresh at runtime."""
        import webui
        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        for handler in handlers:
            if getattr(handler.fn, "__name__", "") != "on_file_list_change":
                continue
            import inspect
            required = len(inspect.signature(handler.fn).parameters)
            returned = handler.fn(self.working_directory_path, *self.arguments(required - 1))
            self.assertIsInstance(returned, tuple)
            self.assertEqual(len(returned), len(handler.outputs))


class WiringTests(unittest.TestCase):
    """Every handler must return as many values as it is wired to display.

    FileListChangeTests guards on_file_list_change by calling it; this covers the
    rest statically, including the ones that would need a real GROMACS run or a
    launched subprocess to reach. A handler wired to one output too many fails at
    runtime with nothing in the logs to explain it.
    """

    @staticmethod
    def _return_width(value, known_widths, module_name):
        """Infer tuple width, including ``(*other_handler(), *reset())``."""
        import ast

        if isinstance(value, ast.Tuple):
            width = 0
            for element in value.elts:
                if not isinstance(element, ast.Starred):
                    width += 1
                    continue
                call = element.value
                if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)):
                    return None
                nested = known_widths.get((module_name, call.func.id))
                if nested is None:
                    return None
                width += nested
            return width
        if value is not None and not isinstance(value, ast.Constant):
            return 1
        return None

    @staticmethod
    def return_widths():
        """{(module, function): number of values returned}, from the source.

        Keyed by module because the two tabs define handlers of the same name
        with different shapes: on_open_working_directory returns five values in
        one tab and six in the other.
        """
        import ast
        import pathlib

        widths = {}
        for name in ("protein_md_simulation.py", "protein_ligand_complex_md_simulation.py"):
            tree = ast.parse(pathlib.Path(name).read_text(encoding="utf-8"))
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef) or not node.name.startswith("on_"):
                    continue
                found = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return):
                        value = sub.value
                    elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Yield):
                        value = sub.value.value
                    else:
                        continue
                    width = WiringTests._return_width(value, widths, name[:-3])
                    if width is not None:
                        found.add(width)
                # Only handlers whose exits already agree; the next test covers
                # the ones that do not.
                if len(found) == 1:
                    widths[(name[:-3], node.name)] = found.pop()
        return widths

    def test_every_exit_of_a_handler_returns_the_same_number_of_values(self):
        """An error path one value short breaks only when something goes wrong."""
        import ast
        import pathlib

        known_widths = self.return_widths()
        for name in ("protein_md_simulation.py", "protein_ligand_complex_md_simulation.py"):
            tree = ast.parse(pathlib.Path(name).read_text(encoding="utf-8"))
            for node in tree.body:
                if not isinstance(node, ast.FunctionDef) or not node.name.startswith("on_"):
                    continue
                found = set()
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Return):
                        value = sub.value
                    elif isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Yield):
                        value = sub.value.value
                    else:
                        continue
                    width = self._return_width(value, known_widths, name[:-3])
                    if width is not None:
                        found.add(width)
                with self.subTest(module=name, handler=node.name):
                    self.assertLessEqual(len(found), 1,
                                         f"{node.name} exits with {sorted(found)} values")

    def test_every_handler_matches_the_outputs_it_is_wired_to(self):
        import webui

        widths = self.return_widths()
        handlers = (webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                    else webui.blocks.fns)
        checked = 0
        for handler in handlers:
            key = (getattr(handler.fn, "__module__", ""), getattr(handler.fn, "__name__", ""))
            if key not in widths or not handler.outputs:
                continue
            with self.subTest(module=key[0], handler=key[1]):
                self.assertEqual(len(handler.outputs), widths[key])
            checked += 1

        self.assertGreater(checked, 50, "expected to check most of the wired handlers")

    def test_initial_and_continuation_controls_share_one_production_state(self):
        """The two buttons target one -deffnm prefix and therefore one live job."""
        import webui

        handlers = list(webui.blocks.fns.values() if hasattr(webui.blocks.fns, "values")
                        else webui.blocks.fns)
        for module_name in ("protein_md_simulation",
                            "protein_ligand_complex_md_simulation"):
            by_name = {
                handler.fn.__name__: handler
                for handler in handlers
                if getattr(handler.fn, "__module__", "") == module_name
                and getattr(handler.fn, "__name__", "") in {
                    "on_run_prod_md", "on_continue_prod_md"}
            }
            with self.subTest(module=module_name):
                self.assertEqual(set(by_name), {"on_run_prod_md", "on_continue_prod_md"})
                initial = by_name["on_run_prod_md"]
                continuation = by_name["on_continue_prod_md"]
                self.assertIs(initial.inputs[-1], continuation.inputs[-1])
                self.assertIs(initial.outputs[-2], continuation.outputs[-2])


class LigandUploadTests(WorkingDirectoryTestCase):
    """The analysis selects the ligand as "resname LIG", so the upload enforces it."""

    def upload(self, content, name="ligand.pdb", residue_name="LIG"):
        source = os.path.join(tempfile.mkdtemp(), name)
        self.addCleanup(shutil.rmtree, os.path.dirname(source), ignore_errors=True)
        with open(source, "w") as handle:
            handle.write(content)
        return complex_workflow.on_upload_ligand_structure_file(
            self.working_directory_path, name, residue_name, source)

    def test_an_unk_ligand_is_stored_as_lig(self):
        files, status = self.upload(UNK_LIGAND_PDB)

        self.assertIn("ligand.pdb", files)
        with open(self.path("ligand.pdb")) as handle:
            stored = handle.read()
        self.assertNotIn("UNK", stored)
        self.assertIn("LIG", stored)

        plain = self.plain_text(status)
        self.assertIn("uploaded successfully", plain)
        self.assertIn("UNK", plain)                    # the rename is reported, not silent

        universe = mda.Universe(self.path("ligand.pdb"))
        self.assertEqual(universe.select_atoms("resname LIG").n_atoms, 2)

    def test_a_ligand_already_named_lig_uploads_unchanged(self):
        content = UNK_LIGAND_PDB.replace("UNK", "LIG")
        files, status = self.upload(content)

        self.assertIn("ligand.pdb", files)
        with open(self.path("ligand.pdb")) as handle:
            self.assertEqual(handle.read(), content)
        self.assertNotIn("renamed", self.plain_text(status))

    def test_a_ligand_with_an_empty_residue_field_is_named_lig(self):
        """The regression that made the 3BAJ_5a complex job unanalysable.

        Real ligand PDBs come with columns 18-20 blank. Those records were being
        skipped by the guard that leaves a bare "TER" alone, so the file reached
        acpype unnamed, came back as UNK, and "resname LIG" then matched nothing.
        """
        blank = UNK_LIGAND_PDB.replace("UNK", "   ")
        files, status = self.upload(blank)

        with open(self.path("ligand.pdb")) as handle:
            stored = handle.read()
        universe = mda.Universe(self.path("ligand.pdb"))
        self.assertEqual(universe.select_atoms("resname LIG").n_atoms, 2)
        self.assertIn("(blank)", self.plain_text(status))
        self.assertNotIn("HETATM    1  C1     ", stored)

    def test_the_named_residue_is_the_one_renamed(self):
        """A file holding more than the ligand: only the named residue moves."""
        mixed = (UNK_LIGAND_PDB.replace("END\n", "")
                 + "HETATM    3  O   HOH A 902      20.000  20.000  20.000  1.00  0.00           O\n"
                 + "END\n")
        files, status = self.upload(mixed, residue_name="UNK")

        universe = mda.Universe(self.path("ligand.pdb"))
        self.assertEqual(universe.select_atoms("resname LIG").n_atoms, 2)
        self.assertEqual(universe.select_atoms("resname HOH").n_atoms, 1)
        self.assertIn("UNK", self.plain_text(status))

    def test_a_name_absent_from_the_file_falls_back_to_renaming_everything(self):
        """An uploaded ligand file is the ligand, so the default still works when
        the residue is called something the user did not type."""
        files, status = self.upload(UNK_LIGAND_PDB.replace("UNK", "5A "), residue_name="LIG")

        universe = mda.Universe(self.path("ligand.pdb"))
        self.assertEqual(universe.select_atoms("resname LIG").n_atoms, 2)
        self.assertIn("5A", self.plain_text(status))

    def test_a_protein_upload_keeps_its_own_residue_names(self):
        source = write_structure_pdb(os.path.join(tempfile.mkdtemp(), "protein.pdb"))
        self.addCleanup(shutil.rmtree, os.path.dirname(source), ignore_errors=True)

        complex_workflow.on_upload_protein_structure_file(
            self.working_directory_path, "protein.pdb", source)

        with open(self.path("protein.pdb")) as handle:
            self.assertIn("GLY", handle.read())


class LigandTopologyGenerationTests(WorkingDirectoryTestCase):
    def test_acpype_position_restraints_are_copied_with_the_itp(self):
        def fake_acpype(_cmd, cwd):
            ligand_directory = os.path.join(cwd, "drug.acpype")
            os.makedirs(ligand_directory)
            outputs = {
                "drug_GMX.gro": "Ligand\n0\n1.0 1.0 1.0\n",
                "drug_GMX.itp": "[ moleculetype ]\nDrug_X 3\n",
                "posre_drug.itp": "[ position_restraints ]\n1 1 1000 1000 1000\n",
            }
            for file_name, content in outputs.items():
                with open(os.path.join(ligand_directory, file_name), "w") as handle:
                    handle.write(content)

        with unittest.mock.patch.object(
            complex_workflow, "run_checked_command", side_effect=fake_acpype
        ):
            files, status = complex_workflow.on_generate_ligand_topology(
                self.working_directory_path, "drug.pdb", "drug", 0, "bcc", "gaff2"
            )

        self.assertIn("drug_GMX.gro", files)
        self.assertIn("drug_GMX.itp", files)
        self.assertIn("posre_drug.itp", files)
        self.assertTrue(os.path.isdir(self.path("drug.acpype")))
        self.assertIn("successfully", self.plain_text(status))
        with open(self.path("posre_drug.itp")) as handle:
            self.assertIn("[ position_restraints ]", handle.read())

    def test_acpype_ligand_atomtypes_are_published_with_atomic_numbers(self):
        ligand_itp = textwrap.dedent("""\
            ; generated by acpype
            [ atomtypes ]
            c3 c3 0.00000 0.00000 A 0.339967 0.457730

            [ moleculetype ]
            Drug_X 3

            [ atoms ]
            1 c3 1 LIG C1 1 0.0 12.011
            """)

        def fake_acpype(_cmd, cwd):
            ligand_directory = os.path.join(cwd, "drug.acpype")
            os.makedirs(ligand_directory)
            with open(os.path.join(ligand_directory, "drug_GMX.gro"), "w") as handle:
                handle.write("Ligand\n1\n    1LIG     C1    1   0.0 0.0 0.0\n1 1 1\n")
            with open(os.path.join(ligand_directory, "drug_GMX.itp"), "w") as handle:
                handle.write(ligand_itp)

        with unittest.mock.patch.object(
            complex_workflow, "run_checked_command", side_effect=fake_acpype
        ):
            _, status = complex_workflow.on_generate_ligand_topology(
                self.working_directory_path, "drug.pdb", "drug", 0, "bcc", "gaff2"
            )

        self.assertIn("successfully", self.plain_text(status))
        for path in (
            self.path("drug_GMX.itp"),
            os.path.join(self.path("drug.acpype"), "drug_GMX.itp"),
        ):
            with self.subTest(path=path), open(path) as handle:
                self.assertRegex(handle.read(), r"(?m)^c3\s+c3\s+6\s+0\.00000")


class IonValidationWarningPolicyTests(WorkingDirectoryTestCase):
    GROMOS_WARNING = """WARNING 1 [file topol.top, line 2]:
  The GROMOS force fields have been parametrized with a physically incorrect
  multiple-time-stepping scheme for a twin-range cut-off. When used with a
  single-range cut-off, physical properties might differ."""
    NET_CHARGE_WARNING = """WARNING 2 [file topol.top, line 10]:
  You are using Ewald electrostatics in a system with net charge. This can lead
  to artifacts due to the uniform background charge. We suggest to neutralize
  your system with counter ions."""
    UNRELATED_WARNING = """WARNING 3 [file topol.top, line 20]:
  Atom names do not match and require manual inspection."""
    EXCLUDED_DISTANCE_WARNING = """WARNING 1 [file .validate_ions.mdp]:
  The largest distance between excluded atoms is 2.281 nm between atom
  10880 and 10886, which is larger than the cut-off distance. This will lead
  to missing long-range corrections in the forces and energies."""

    @staticmethod
    def generic_warning(number):
        return (f"WARNING {number} [file .validate_ions.mdp]:\n"
                f"  Synthetic accepted warning {number} for boundary testing.")

    @staticmethod
    def warning_output(*blocks, reported_count=None):
        count = len(blocks) if reported_count is None else reported_count
        verb = "was" if count == 1 else "were"
        noun = "WARNING" if count == 1 else "WARNINGS"
        return "\n\n".join(blocks) + f"\n\nThere {verb} {count} {noun}\n"

    def invoke(self, force_field, output, allow_net_charge_warning,
               max_warnings=0):
        with open(self.path("ions.gro"), "w") as handle:
            handle.write("ions\n0\n1 1 1\n")
        with open(self.path("ions.top"), "w") as handle:
            handle.write(f'#include "{force_field}.ff/forcefield.itp"\n')
        commands = []

        def runner(command, cwd):
            commands.append(command)
            return subprocess.CompletedProcess(
                command, 0, stdout="", stderr=output)

        result = utils.validate_ionized_system_with_grompp(
            self.path("ions.gro"), self.path("ions.top"),
            self.working_directory_path, runner=runner,
            allow_net_charge_warning=allow_net_charge_warning,
            max_warnings=max_warnings)
        return result, commands[0]

    def test_expected_net_charge_and_gromos_warnings_are_narrowly_allowed(self):
        cases = (
            ("amber99sb-ildn", (self.NET_CHARGE_WARNING,), True, "1", True),
            ("gromos54a7", (self.GROMOS_WARNING,), False, "1", False),
            ("gromos54a7",
             (self.GROMOS_WARNING, self.NET_CHARGE_WARNING), True, "2", True),
        )
        for force_field, warnings, allow_charge, maxwarn, reports_charge in cases:
            with self.subTest(force_field=force_field, warnings=len(warnings)):
                result, command = self.invoke(
                    force_field, self.warning_output(*warnings), allow_charge)
                self.assertEqual(
                    command[command.index("-maxwarn") + 1], maxwarn)
                self.assertEqual(result is not None, reports_charge)

    def test_unexpected_or_unrequested_warnings_are_rejected(self):
        cases = (
            ("amber99sb-ildn", (self.NET_CHARGE_WARNING,), False),
            ("amber99sb-ildn", (self.UNRELATED_WARNING,), True),
            ("gromos54a7",
             (self.GROMOS_WARNING, self.NET_CHARGE_WARNING), False),
            ("amber99sb-ildn",
             (self.NET_CHARGE_WARNING, self.NET_CHARGE_WARNING), True),
        )
        for force_field, warnings, allow_charge in cases:
            with self.subTest(force_field=force_field, warnings=len(warnings)), \
                    self.assertRaisesRegex(ValueError, "narrow|same allowed"):
                self.invoke(
                    force_field, self.warning_output(*warnings), allow_charge)

    def test_warning_summary_must_match_the_parsed_blocks(self):
        with self.assertRaisesRegex(ValueError, "account for every warning"):
            self.invoke(
                "amber99sb-ildn",
                self.warning_output(
                    self.NET_CHARGE_WARNING, reported_count=2),
                True)

    def test_positive_maxwarn_accepts_other_warnings_and_reports_them(self):
        result, command = self.invoke(
            "amber99sb-ildn",
            self.warning_output(self.EXCLUDED_DISTANCE_WARNING),
            False,
            max_warnings=5,
        )

        self.assertEqual(command[command.index("-maxwarn") + 1], "5")
        self.assertIn("1 GROMACS warning", result)
        self.assertIn("Max Warnings=5", result)
        self.assertIn("server terminal", result)

    def test_positive_maxwarn_with_no_observed_warning_needs_no_notice(self):
        result, command = self.invoke(
            "amber99sb-ildn", "", False, max_warnings=5)

        self.assertEqual(command[command.index("-maxwarn") + 1], "5")
        self.assertIsNone(result)

    def test_positive_maxwarn_accepts_exactly_the_selected_limit(self):
        warnings = tuple(self.generic_warning(number) for number in range(1, 6))
        result, command = self.invoke(
            "amber99sb-ildn", self.warning_output(*warnings), False,
            max_warnings=5)

        self.assertEqual(command[command.index("-maxwarn") + 1], "5")
        self.assertIn("5 GROMACS warning", result)

    def test_positive_maxwarn_rejects_a_success_result_above_the_limit(self):
        warnings = tuple(self.generic_warning(number) for number in range(1, 7))

        with self.assertRaisesRegex(
                ValueError, "exceeding Max Warnings=5"):
            self.invoke(
                "amber99sb-ildn", self.warning_output(*warnings), False,
                max_warnings=5)


class IonAdditionContractTests(WorkingDirectoryTestCase):
    class SuccessfulGenion:
        returncode = 0

        def __init__(self, command, **_kwargs):
            self.command = command
            with open(command[command.index("-o") + 1], "w") as handle:
                handle.write("ions\n0\n1 1 1\n")

        def communicate(self, input):
            return "", ""

    def setUp(self):
        super().setUp()
        with open(self.path("input.top"), "w") as handle:
            handle.write('#include "amber99sb-ildn.ff/forcefield.itp"\n')

    def run_ions(self, module, mode="Concentration", concentration=150,
                 cation_charge=1, anion_charge=-1,
                 number_of_cations=5, number_of_anions=5,
                 neutralize=True, cation_name="NA", anion_name="CL",
                 max_warnings=5):
        captured = []

        def launch(command, **kwargs):
            captured.append(command)
            return self.SuccessfulGenion(command, **kwargs)

        with unittest.mock.patch.object(module, "_find_sol_group", return_value="13"), \
                unittest.mock.patch.object(module.subprocess, "Popen", side_effect=launch), \
                unittest.mock.patch.object(module, "run_checked_command") as validate:
            result = module.on_add_ions(
                self.working_directory_path, "ions.tpr", "ions.gro",
                "input.top", "ions.top", cation_name, anion_name, mode,
                concentration, cation_charge, anion_charge, number_of_cations,
                number_of_anions, neutralize, max_warnings)
        return captured, result

    def test_concentration_mode_passes_multivalent_ion_charges(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                commands, (_, status) = self.run_ions(
                    module, cation_name="MG", cation_charge=2,
                    anion_name="CL", anion_charge=-1)
                self.assertIn("successfully", self.plain_text(status))
                self.assertEqual(len(commands), 1)
                command = commands[0]
                self.assertEqual(command[command.index("-pq") + 1], "2")
                self.assertEqual(command[command.index("-nq") + 1], "-1")
                self.assertEqual(command[command.index("-conc") + 1], "0.15")
                self.assertNotIn("-np", command)
                self.assertNotIn("-nn", command)
                self.assertNotIn("-maxwarn", command)

    def test_number_mode_uses_exact_validated_counts_and_charges(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                commands, (_, status) = self.run_ions(
                    module, mode="Number", cation_name="CA", cation_charge=2,
                    anion_name="BR", anion_charge=-1,
                    number_of_cations=7, number_of_anions=11)
                self.assertIn("successfully", self.plain_text(status))
                command = commands[0]
                for option, value in (("-pq", "2"), ("-nq", "-1"),
                                      ("-np", "7"), ("-nn", "11")):
                    self.assertEqual(command[command.index(option) + 1], value)
                self.assertNotIn("-conc", command)

    def test_known_ion_names_reject_inconsistent_charges_before_subprocess(self):
        cases = []
        for name in ("NA", "K", "LI"):
            cases.append((name, 2, "CL", -1, name, "+1"))
        for name in ("MG", "CA", "ZN"):
            cases.append((name, 1, "CL", -1, name, "+2"))
        for name in ("CL", "F", "BR", "I"):
            cases.append(("NA", 1, name, -2, name, "-1"))

        for module in (workflow, complex_workflow):
            for mode in ("Concentration", "Number"):
                for (cation_name, cation_charge, anion_name, anion_charge,
                     expected_name, expected_charge) in cases:
                    with self.subTest(module=module.__name__, mode=mode,
                                      ion=expected_name):
                        commands, (_, status) = self.run_ions(
                            module, mode=mode,
                            cation_name=cation_name,
                            cation_charge=cation_charge,
                            anion_name=anion_name,
                            anion_charge=anion_charge)
                        self.assertEqual(commands, [])
                        message = self.plain_text(status)
                        self.assertIn(
                            f"ion residue name '{expected_name}'", message)
                        self.assertIn(
                            f"requires charge {expected_charge}", message)

    def test_unlisted_custom_ion_names_remain_available(self):
        for module in (workflow, complex_workflow):
            for mode in ("Concentration", "Number"):
                with self.subTest(module=module.__name__, mode=mode):
                    commands, (_, status) = self.run_ions(
                        module, mode=mode, cation_name="X3p",
                        cation_charge=3, anion_name="x2N", anion_charge=-2)
                    self.assertEqual(len(commands), 1)
                    command = commands[0]
                    self.assertEqual(command[command.index("-pname") + 1], "X3p")
                    self.assertEqual(command[command.index("-nname") + 1], "x2N")
                    self.assertEqual(command[command.index("-pq") + 1], "3")
                    self.assertEqual(command[command.index("-nq") + 1], "-2")
                    self.assertIn("successfully", self.plain_text(status))

    def test_callers_only_allow_and_surface_intentional_net_charge(self):
        for module in (workflow, complex_workflow):
            for neutralize, validation_result, color in (
                    (True, None, "green"),
                    (False, utils.IONIZED_SYSTEM_NET_CHARGE_WARNING, "orange")):
                with self.subTest(module=module.__name__, neutralize=neutralize), \
                        unittest.mock.patch.object(
                            module, "_find_sol_group", return_value="13"), \
                        unittest.mock.patch.object(
                            module.subprocess, "Popen",
                            side_effect=self.SuccessfulGenion), \
                        unittest.mock.patch.object(
                            module, "validate_ionized_system_with_grompp",
                            return_value=validation_result) as validate:
                    _, status = module.on_add_ions(
                        self.working_directory_path, "ions.tpr", "ions.gro",
                        "input.top", "ions.top", "NA", "CL",
                        "Concentration", 150, 1, -1, 0, 0, neutralize, 4)

                self.assertIs(
                    validate.call_args.kwargs["allow_net_charge_warning"],
                    not neutralize)
                self.assertEqual(
                    validate.call_args.kwargs["max_warnings"], 4)
                self.assertIn(f"color:{color}", status)
                self.assertEqual(
                    "uniform background charge" in self.plain_text(status),
                    not neutralize)

    def test_ion_names_are_normalized_and_malformed_values_are_rejected(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__, case="normalization"):
                commands, (_, status) = self.run_ions(
                    module, cation_name="na", anion_name="cl")
                self.assertIn("successfully", self.plain_text(status))
                command = commands[0]
                self.assertEqual(command[command.index("-pname") + 1], "NA")
                self.assertEqual(command[command.index("-nname") + 1], "CL")

            for bad_name in ("", " NA", "SIXLET", "N A", "N\nA", None):
                with self.subTest(module=module.__name__, bad_name=bad_name):
                    commands, (_, status) = self.run_ions(
                        module, cation_name=bad_name)
                    self.assertEqual(commands, [])
                    self.assertIn("1 to 5", self.plain_text(status))

    def test_genion_success_is_not_published_when_topology_lacks_the_ion(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                with open(self.path("ions.gro"), "w") as handle:
                    handle.write("known-good structure")
                with open(self.path("ions.top"), "w") as handle:
                    handle.write("known-good topology")

                with unittest.mock.patch.object(
                        module, "_find_sol_group", return_value="13"), \
                        unittest.mock.patch.object(
                            module.subprocess, "Popen",
                            side_effect=self.SuccessfulGenion), \
                        unittest.mock.patch.object(
                            module, "run_checked_command",
                            side_effect=RuntimeError(
                                "No such moleculetype K")) as validate:
                    _, status = module.on_add_ions(
                        self.working_directory_path, "ions.tpr", "ions.gro",
                        "input.top", "ions.top", "K", "CL", "Number",
                        150, 1, -1, 2, 2, False)

                self.assertEqual(validate.call_count, 1)
                validation_command = validate.call_args.args[0]
                self.assertEqual(validation_command[1], "grompp")
                self.assertEqual(
                    validation_command[validation_command.index("-maxwarn") + 1],
                    "5",
                )
                self.assertIn(".genion_stage_", validation_command[
                    validation_command.index("-c") + 1])
                self.assertIn("No such moleculetype K", self.plain_text(status))
                with open(self.path("ions.gro")) as handle:
                    self.assertEqual(handle.read(), "known-good structure")
                with open(self.path("ions.top")) as handle:
                    self.assertEqual(handle.read(), "known-good topology")

    def test_warning_count_above_maxwarn_preserves_previous_ion_outputs(self):
        warnings = tuple(
            IonValidationWarningPolicyTests.generic_warning(number)
            for number in range(1, 7)
        )
        warning_output = IonValidationWarningPolicyTests.warning_output(*warnings)

        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                with open(self.path("ions.gro"), "w") as handle:
                    handle.write("known-good structure")
                with open(self.path("ions.top"), "w") as handle:
                    handle.write("known-good topology")

                commands = []

                def grompp_returns_too_many_warnings(command, cwd):
                    commands.append(command)
                    return subprocess.CompletedProcess(
                        command, 0, stdout="", stderr=warning_output)

                with unittest.mock.patch.object(
                        module, "_find_sol_group", return_value="13"), \
                        unittest.mock.patch.object(
                            module.subprocess, "Popen",
                            side_effect=self.SuccessfulGenion), \
                        unittest.mock.patch.object(
                            module, "run_checked_command",
                            side_effect=grompp_returns_too_many_warnings):
                    _, status = module.on_add_ions(
                        self.working_directory_path, "ions.tpr", "ions.gro",
                        "input.top", "ions.top", "NA", "CL", "Concentration",
                        150, 1, -1, 0, 0, True, 5)

                self.assertEqual(len(commands), 1)
                self.assertEqual(
                    commands[0][commands[0].index("-maxwarn") + 1], "5")
                self.assertIn(
                    "exceeding Max Warnings=5", self.plain_text(status))
                with open(self.path("ions.gro")) as handle:
                    self.assertEqual(handle.read(), "known-good structure")
                with open(self.path("ions.top")) as handle:
                    self.assertEqual(handle.read(), "known-good topology")

    def test_invalid_mode_and_numeric_values_never_reach_genion(self):
        cases = (
            ({"mode": "Approximate"}, "mode"),
            ({"concentration": float("nan")}, "concentration"),
            ({"concentration": 1001}, "concentration"),
            ({"cation_charge": 1.5}, "Cation charge"),
            ({"cation_charge": True}, "Cation charge"),
            ({"anion_charge": -1.5}, "Anion charge"),
            ({"mode": "Number", "number_of_cations": 2.5}, "Number of cations"),
            ({"mode": "Number", "number_of_anions": -1}, "Number of anions"),
            ({"neutralize": 1}, "Neutralize"),
            ({"max_warnings": -1}, "Max Warnings"),
            ({"max_warnings": 1.5}, "Max Warnings"),
            ({"max_warnings": 11}, "Max Warnings"),
        )
        for module in (workflow, complex_workflow):
            for arguments, expected in cases:
                with self.subTest(module=module.__name__, arguments=arguments), \
                        unittest.mock.patch.object(module, "_find_sol_group") as find, \
                        unittest.mock.patch.object(module.subprocess, "Popen") as launch:
                    _, status = module.on_add_ions(
                        self.working_directory_path, "ions.tpr", "ions.gro",
                        "input.top", "ions.top", "NA", "CL",
                        arguments.get("mode", "Concentration"),
                        arguments.get("concentration", 150),
                        arguments.get("cation_charge", 1),
                        arguments.get("anion_charge", -1),
                        arguments.get("number_of_cations", 5),
                        arguments.get("number_of_anions", 5),
                        arguments.get("neutralize", True),
                        arguments.get("max_warnings", 5))
                find.assert_not_called()
                launch.assert_not_called()
                self.assertIn(expected, self.plain_text(status))

    def test_hidden_mode_irrelevant_numeric_values_are_ignored(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__, mode="Concentration"):
                commands, (_, status) = self.run_ions(
                    module, mode="Concentration",
                    number_of_cations=2.5, number_of_anions=-100)
                self.assertEqual(len(commands), 1)
                self.assertIn("successfully", self.plain_text(status))

            with self.subTest(module=module.__name__, mode="Number"):
                commands, (_, status) = self.run_ions(
                    module, mode="Number", concentration=float("nan"))
                self.assertEqual(len(commands), 1)
                self.assertIn("successfully", self.plain_text(status))


class EnergyMinimizationHardwareTests(WorkingDirectoryTestCase):
    """GROMACS has no GPU PME for the minimisers, so this step must stay on the CPU."""

    def run_minimization(self, module, use_gpu):
        with unittest.mock.patch.object(utils, "run_checked_command") as run:
            module.on_run_energy_minimization(self.working_directory_path, "em.tpr", 2, 2, use_gpu)
        return run.call_args

    def test_cpu_slots_use_openmp_without_domain_decomposition(self):
        for module in (workflow, complex_workflow):
            for use_gpu in (True, False):
                with self.subTest(module=module.__name__, use_gpu=use_gpu):
                    call = self.run_minimization(module, use_gpu)
                    cmd = call.args[0]
                    self.assertNotIn("gpu", cmd)
                    for task in ("-nb", "-pme", "-bonded"):
                        self.assertEqual(cmd[cmd.index(task) + 1], "cpu")
                    self.assertEqual(cmd[cmd.index("-ntmpi") + 1], "1")
                    self.assertEqual(cmd[cmd.index("-ntomp") + 1], "4")
                    self.assertEqual(call.kwargs["env"]["GMX_DD_SINGLE_RANK"], "0")
                    self.assertEqual(call.kwargs["env"]["OMP_NUM_THREADS"], "4")

    def test_progress_and_final_status_when_the_step_limit_is_reached(self):
        progress = unittest.mock.Mock()

        def simulate_mdrun(*args, on_stderr_line, **kwargs):
            for line in ("Tolerance (Fmax) = 1000", "Step= 5, Dmax= 0.01 nm, Fmax= 2400, atom= 7",
                         "writing lowest energy coordinates.",
                         "Steepest Descents did not converge to Fmax < 1000 in 5 steps.",
                         "Maximum force = 2400 on atom 7"):
                on_stderr_line(line + "\n")

        with unittest.mock.patch.object(utils, "run_checked_command", side_effect=simulate_mdrun):
            _, status = workflow.on_run_energy_minimization(
                self.working_directory_path, "em.tpr", 1, 1, False, progress)
        progress.assert_any_call((5, None), desc="Step 5 · Fmax 2400 · target 1000")
        progress.assert_any_call((0, None), desc="Writing minimized coordinates")
        self.assertIn("color:orange", status)
        self.assertIn("did not converge", status)
        self.assertIn("Maximum force", status)


class NNPotUiTests(unittest.TestCase):
    def test_timestep_slider_update_is_valid_in_both_modes(self):
        for active, expected in (
                (True, (0.0001, 0.001, 0.001, 0.0001)),
                (False, (0.001, 0.002, 0.002, 0.001))):
            with self.subTest(active=active), unittest.mock.patch.object(
                    complex_workflow, "get_nnpot_unavailable_reason",
                    return_value=None):
                _, update = complex_workflow.on_toggle_nnpot(
                    active, "ani2x", 0.002)

            values = (
                update["minimum"], update["maximum"],
                update["value"], update["step"])
            self.assertEqual(values, expected)
            self.assertLess(update["minimum"], update["maximum"])
            # Gradio rejects degenerate ranges at component construction; this
            # catches update payloads that would fail in the browser.
            complex_workflow.gr.Slider(
                minimum=update["minimum"], maximum=update["maximum"],
                value=update["value"], step=update["step"])

    def test_protein_workflow_has_no_positive_nnpot_api_or_controls(self):
        import inspect
        import gradio as gr
        import webui

        self.assertNotIn("on_toggle_nnpot", workflow.__dict__)
        for handler_name in (
                "on_generate_prod_md_mdp_file", "on_generate_prod_md_tpr_file",
                "on_run_prod_md", "on_continue_prod_md"):
            parameters = inspect.signature(
                getattr(workflow, handler_name)).parameters
            self.assertFalse(
                [name for name in parameters if "nnpot" in name.lower()],
                f"{handler_name} still exposes NNPot inputs")

        nnpot_checkboxes = [
            block for block in webui.blocks.blocks.values()
            if isinstance(block, gr.Checkbox)
            and getattr(block, "label", None)
            == "Use Machine Learning Potential (NNPot)"
        ]
        self.assertEqual(len(nnpot_checkboxes), 1)


class ResourceValidationTests(WorkingDirectoryTestCase):
    """Slider bounds are presentation only; callbacks must distrust API input."""

    MDRUN_HANDLERS = (
        "on_run_energy_minimization",
        "on_run_nvt_equilibration",
        "on_run_npt_equilibration",
        "on_run_prod_md",
        "on_continue_prod_md",
    )

    def invoke(self, module, handler_name, mpi_rank, omp_threads,
               nnpot=False):
        handler = getattr(module, handler_name)
        if handler_name == "on_run_energy_minimization":
            return handler(
                self.working_directory_path, "md.tpr", mpi_rank, omp_threads,
                False)

        state = utils.ProcessStateDict()
        if handler_name in ("on_run_nvt_equilibration",
                            "on_run_npt_equilibration"):
            return handler(
                self.working_directory_path, "md.tpr", mpi_rank, omp_threads,
                False, state)
        if handler_name == "on_run_prod_md":
            preflight_name = (
                "require_classical_tpr" if module is workflow
                else "resolve_nnpot_launch_state")
            with unittest.mock.patch.object(
                    module, preflight_name, return_value=nnpot):
                if module is workflow:
                    return handler(
                        self.working_directory_path, "md.tpr", mpi_rank,
                        omp_threads, False, state)
                return handler(
                    self.working_directory_path, "md.tpr", mpi_rank, omp_threads,
                    nnpot, False, state)
        for name in ("md.tpr", "md.cpt"):
            with open(self.path(name), "ab"):
                pass
        preflight_name = (
            "require_classical_tpr" if module is workflow
            else "resolve_nnpot_launch_state")
        with unittest.mock.patch.object(
                module, preflight_name, return_value=nnpot):
            if module is workflow:
                return handler(
                    self.working_directory_path, "md.tpr", "md.cpt", mpi_rank,
                    omp_threads, False, state)
            return handler(
                self.working_directory_path, "md.tpr", "md.cpt", mpi_rank,
                omp_threads, nnpot, False, state)

    def test_every_mdrun_callback_rejects_nonpositive_resources_before_launch(self):
        for module in (workflow, complex_workflow):
            for handler_name in self.MDRUN_HANDLERS:
                for mpi_rank, omp_threads, label in (
                        (0, 1, "MPI ranks"), (1, 0, "OpenMP threads")):
                    with self.subTest(module=module.__name__, handler=handler_name,
                                      label=label), \
                            unittest.mock.patch.object(
                                module, "run_checked_command") as checked, \
                            unittest.mock.patch.object(module, "subprocess") as process:
                        result = self.invoke(
                            module, handler_name, mpi_rank, omp_threads)
                    checked.assert_not_called()
                    process.Popen.assert_not_called()
                    status = result[1]
                    self.assertIn(label, self.plain_text(status))
                    self.assertIn("positive integer", self.plain_text(status))

    def test_resource_values_are_strict_integers_and_individually_bounded(self):
        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                for value in (True, 1.0, "1"):
                    with self.subTest(value=value), self.assertRaisesRegex(
                            ValueError, "positive integer"):
                        module._validate_positive_integer_resource(
                            value, "MPI ranks", 8)
                with self.assertRaisesRegex(ValueError, "server's limit of 8"):
                    module._validate_positive_integer_resource(
                        9, "MPI ranks", 8)
                with self.assertRaisesRegex(ValueError, "server's limit of 128"):
                    module._validate_positive_integer_resource(
                        129, "OpenMP threads", 128)

    def test_mpi_times_openmp_cannot_oversubscribe_logical_cpus(self):
        for module in (workflow, complex_workflow):
            def cpu_count(logical=True):
                return 4 if logical else 2

            with self.subTest(module=module.__name__), \
                    unittest.mock.patch.object(
                        module.psutil, "cpu_count", side_effect=cpu_count):
                with self.assertRaisesRegex(
                        ValueError,
                        r"MPI ranks \(2\) × OpenMP threads \(3\).*6 CPU threads.*only 4"):
                    module._validate_mdrun_resources(2, 3)

    def test_nnpot_forces_one_rank_before_resource_validation(self):
        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            with self.subTest(handler=handler_name), \
                    unittest.mock.patch.object(
                        complex_workflow, "_validate_mdrun_resources",
                        side_effect=ValueError("validation sentinel")) as validate, \
                    unittest.mock.patch.object(
                        complex_workflow, "subprocess") as process:
                result = self.invoke(
                    complex_workflow, handler_name, 10**9, 1, nnpot=True)
            validate.assert_called_once_with(1, 1)
            process.Popen.assert_not_called()
            self.assertIn("validation sentinel", self.plain_text(result[1]))


class GpuCheckboxTests(WorkingDirectoryTestCase):
    """Unticking "Use GPU" has to reach the CPU, not just stop asking for the GPU."""

    RUN_HANDLERS = ("on_run_nvt_equilibration", "on_run_npt_equilibration",
                    "on_run_prod_md", "on_continue_prod_md")

    def launch(self, module, handler_name, use_gpu, nnpot=False, mpi_rank=1,
               tpr_nnpot=None):
        import inspect
        handler = getattr(module, handler_name)
        arguments = {}
        for name, parameter in inspect.signature(handler).parameters.items():
            if name == "working_directory_path":
                arguments[name] = self.working_directory_path
            elif name.endswith("process_state"):
                arguments[name] = utils.ProcessStateDict()
            elif name == "run_input_file_name":
                arguments[name] = "md.tpr"
            elif name == "checkpoint_file_name":
                arguments[name] = "md.cpt"
            elif name == "mpi_rank":
                arguments[name] = mpi_rank
            elif name == "use_gpu":
                arguments[name] = use_gpu
            elif name == "prod_md_nnpot_active":
                arguments[name] = nnpot
            elif parameter.annotation is bool:
                arguments[name] = False
            else:
                arguments[name] = 1

        if handler_name == "on_continue_prod_md":
            for name in ("md.tpr", "md.cpt"):
                with open(self.path(name), "wb") as handle:
                    handle.write(b"test")

        if tpr_nnpot is None:
            tpr_nnpot = nnpot
        preflight_name = (
            "require_classical_tpr" if module is workflow
            else "resolve_nnpot_launch_state")
        preflight_result = None if module is workflow else tpr_nnpot
        with unittest.mock.patch.object(module, "subprocess") as fake_subprocess, \
                unittest.mock.patch.object(
                    module, preflight_name,
                    return_value=preflight_result), \
                unittest.mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "8"}), \
                unittest.mock.patch.object(module, "threading"):
            handler(**arguments)
            self.last_launch_kwargs = fake_subprocess.Popen.call_args.kwargs
            return fake_subprocess.Popen.call_args.args[0]

    def assertTaskAssignment(self, cmd, task, hardware):
        """Fail with the command rather than a ValueError when the option is absent."""
        self.assertIn(task, cmd, f"{task} left on auto, which picks a detected GPU: {cmd}")
        self.assertEqual(cmd[cmd.index(task) + 1], hardware, cmd)

    def test_unticking_the_box_pins_every_run_to_the_cpu(self):
        for module in (workflow, complex_workflow):
            for handler_name in self.RUN_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name):
                    cmd = self.launch(module, handler_name, use_gpu=False)
                    env = self.last_launch_kwargs["env"]
                    self.assertEqual(env["GMX_DD_SINGLE_RANK"], "0")
                    self.assertEqual(env["OMP_NUM_THREADS"], cmd[cmd.index("-ntomp") + 1])
                    self.assertNotIn("gpu", cmd)
                    for task in ("-nb", "-pme", "-bonded"):
                        self.assertTaskAssignment(cmd, task, "cpu")

    def test_ticking_the_box_still_offloads(self):
        for module in (workflow, complex_workflow):
            for handler_name in self.RUN_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name):
                    cmd = self.launch(module, handler_name, use_gpu=True)
                    self.assertTaskAssignment(cmd, "-nb", "gpu")

    def test_multi_rank_production_does_not_request_gpu_update(self):
        """GROMACS cannot use the fully GPU-resident update with DD ranks."""
        for module in (workflow, complex_workflow):
            for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
                with self.subTest(module=module.__name__, handler=handler_name):
                    cmd = self.launch(module, handler_name, use_gpu=True, mpi_rank=2)
                    self.assertTaskAssignment(cmd, "-nb", "gpu")
                    for option in ("-pme", "-bonded", "-update"):
                        self.assertNotIn(option, cmd)

    def test_a_neural_network_run_is_left_on_auto_when_the_box_is_ticked(self):
        """Its own offload set is unsafe here, but the model still wants the GPU."""
        cmd = self.launch(
            complex_workflow, "on_run_prod_md", use_gpu=True, nnpot=True)
        self.assertNotIn("-nb", cmd)
        self.assertNotIn("-pme", cmd)

    def test_a_neural_network_run_still_honours_an_unticked_box(self):
        cmd = self.launch(
            complex_workflow, "on_run_prod_md", use_gpu=False, nnpot=True)
        self.assertTaskAssignment(cmd, "-nb", "cpu")

    def test_neural_network_child_environment_honours_gpu_checkbox(self):
        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            for use_gpu, expected_device in ((True, "gpu"), (False, "cpu")):
                with self.subTest(handler=handler_name, use_gpu=use_gpu):
                    self.launch(
                        complex_workflow, handler_name, use_gpu=use_gpu,
                        nnpot=True)
                    environment = self.last_launch_kwargs["env"]
                    self.assertIsInstance(environment, dict)
                    self.assertEqual(
                        environment["GMX_NN_DEVICE"], expected_device)

    def test_tpr_nnpot_state_overrides_an_unchecked_stale_checkbox(self):
        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            with self.subTest(handler=handler_name):
                cmd = self.launch(
                    complex_workflow, handler_name, use_gpu=True, nnpot=False,
                    mpi_rank=4, tpr_nnpot=True)
                self.assertEqual(cmd[cmd.index("-ntmpi") + 1], "1")
                self.assertEqual(
                    self.last_launch_kwargs["env"]["GMX_NN_DEVICE"], "gpu")

    def test_non_nnpot_tpr_overrides_a_checked_stale_checkbox(self):
        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            with self.subTest(handler=handler_name):
                cmd = self.launch(
                    complex_workflow, handler_name, use_gpu=True, nnpot=True,
                    tpr_nnpot=False)
                self.assertTaskAssignment(cmd, "-nb", "gpu")
                self.assertEqual(self.last_launch_kwargs["env"].get("GMX_NN_DEVICE"),
                                 os.environ.get("GMX_NN_DEVICE"))

    def test_an_unsafe_legacy_tpr_is_rejected_before_mdrun(self):
        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            if handler_name == "on_continue_prod_md":
                for name in ("md.tpr", "md.cpt"):
                    with open(self.path(name), "ab"):
                        pass
            state = utils.ProcessStateDict()
            arguments = [self.working_directory_path, "md.tpr"]
            if handler_name == "on_continue_prod_md":
                arguments.append("md.cpt")
            arguments.extend((1, 1, False, True, state))
            with self.subTest(handler=handler_name), \
                    unittest.mock.patch.object(
                        complex_workflow, "resolve_nnpot_launch_state",
                        side_effect=RuntimeError("unsafe legacy NNPot TPR")), \
                    unittest.mock.patch.object(
                        complex_workflow, "subprocess") as process:
                result = getattr(complex_workflow, handler_name)(*arguments)

            process.Popen.assert_not_called()
            self.assertIn("unsafe legacy NNPot TPR", self.plain_text(result[1]))
            self.assertFalse(state["running"])

    def test_protein_workflow_rejects_an_nnpot_tpr_before_mdrun(self):
        for name in ("md.tpr", "md.cpt"):
            with open(self.path(name), "wb") as handle:
                handle.write(b"test")
        nnpot_dump = (
            "inputrec:\n"
            "  nnpot:\n"
            "    active = true\n"
            "    modelfile = custom-model.pt\n")

        for handler_name in ("on_run_prod_md", "on_continue_prod_md"):
            state = utils.ProcessStateDict()
            arguments = [self.working_directory_path, "md.tpr"]
            if handler_name == "on_continue_prod_md":
                arguments.append("md.cpt")
            arguments.extend((1, 1, True, state))
            with self.subTest(handler=handler_name), \
                    unittest.mock.patch.object(
                        utils, "run_checked_command",
                        return_value=subprocess.CompletedProcess(
                            ["gmx", "dump"], 0, stdout=nnpot_dump,
                            stderr="")) as inspect_tpr, \
                    unittest.mock.patch.object(
                        workflow, "subprocess") as process:
                result = getattr(workflow, handler_name)(*arguments)

            inspect_tpr.assert_called_once()
            self.assertEqual(inspect_tpr.call_args.args[0][:3], [
                "gmx", "dump", "-s"])
            process.Popen.assert_not_called()
            self.assertIn("not supported", self.plain_text(result[1]))
            self.assertFalse(state["running"])


class MdrunWorkingDirectoryTests(WorkingDirectoryTestCase):
    """mdrun dumps step<n>b.pdb / step<n>c.pdb into its own working directory.

    Those names are hardcoded and no flag redirects them, so running from the
    repository root scatters crash dumps beside the source files.
    """

    MDRUN_HANDLERS = ("on_run_energy_minimization", "on_run_nvt_equilibration",
                      "on_run_npt_equilibration", "on_run_prod_md", "on_continue_prod_md")

    def invoke(self, module, handler_name):
        """Call one mdrun handler with placeholder arguments, capturing the launch."""
        import inspect
        handler = getattr(module, handler_name)
        arguments = {}
        for name, parameter in inspect.signature(handler).parameters.items():
            if name == "working_directory_path":
                arguments[name] = self.working_directory_path
            elif name.endswith("process_state"):
                arguments[name] = utils.ProcessStateDict()
            elif name == "run_input_file_name":
                arguments[name] = "md.tpr"
            elif name == "checkpoint_file_name":
                arguments[name] = "md.cpt"
            elif name == "progress":
                continue
            elif parameter.annotation is bool:
                arguments[name] = True
            else:
                arguments[name] = 1

        if handler_name == "on_continue_prod_md":
            for name in ("md.tpr", "md.cpt"):
                with open(self.path(name), "wb") as handle:
                    handle.write(b"test")

        preflight_name = (
            "require_classical_tpr" if module is workflow
            else "resolve_nnpot_launch_state")
        preflight_result = (
            None if module is workflow
            else bool(arguments.get("prod_md_nnpot_active")))
        runner_module = utils if handler_name == "on_run_energy_minimization" else module
        with unittest.mock.patch.object(module, "subprocess") as fake_subprocess, \
                unittest.mock.patch.object(runner_module, "run_checked_command") as run, \
                unittest.mock.patch.object(
                    module, preflight_name,
                    return_value=preflight_result), \
                unittest.mock.patch.object(module, "threading"):
            handler(**arguments)
            if run.called:
                return run.call_args.args[0], run.call_args.kwargs.get("cwd")
            call = fake_subprocess.Popen.call_args
            return call.args[0], call.kwargs.get("cwd")

    def test_every_mdrun_launches_inside_the_job_directory(self):
        for module in (workflow, complex_workflow):
            for handler_name in self.MDRUN_HANDLERS:
                with self.subTest(module=module.__name__, handler=handler_name):
                    cmd, cwd = self.invoke(module, handler_name)

                    self.assertEqual(cmd[:2], ["gmx", "mdrun"])
                    # path_security resolves the callback's directory argument.
                    self.assertEqual(cwd, os.path.abspath(self.working_directory_path))
                    # Plain names only: a path here would be resolved against the
                    # job directory a second time and miss.
                    self.assertEqual(cmd[cmd.index("-deffnm") + 1], "md")
                    if handler_name == "on_continue_prod_md":
                        self.assertEqual(cmd[cmd.index("-cpi") + 1], "md.cpt")
                        self.assertIn("-append", cmd)
                    elif handler_name == "on_run_prod_md":
                        # -deffnm also rewrites mdrun's default checkpoint-input
                        # name.  A fresh launch must explicitly point -cpi at a
                        # nonexistent guard path rather than discover md.cpt.
                        checkpoint_input = cmd[cmd.index("-cpi") + 1]
                        self.assertNotEqual(checkpoint_input, "md.cpt")
                        self.assertFalse(os.path.exists(checkpoint_input))
                        self.assertNotIn("-append", cmd)
                    else:
                        self.assertNotIn("-cpi", cmd)

    def test_fresh_production_does_not_discover_the_deffnm_checkpoint(self):
        # This is the exact collision that matters: mdrun treats md.cpt as the
        # implicit -cpi default after `-deffnm md` unless the callback overrides
        # it, turning the UI's fresh-start action into a continuation.
        with open(self.path("md.cpt"), "wb") as handle:
            handle.write(b"existing checkpoint")

        for module in (workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                cmd, _ = self.invoke(module, "on_run_prod_md")
                checkpoint_input = cmd[cmd.index("-cpi") + 1]
                self.assertNotEqual(os.path.abspath(checkpoint_input),
                                    os.path.abspath(self.path("md.cpt")))
                self.assertFalse(os.path.exists(checkpoint_input))


if __name__ == "__main__":
    unittest.main()
