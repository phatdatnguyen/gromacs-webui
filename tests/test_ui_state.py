"""Regression tests for state that must not leak between simulation jobs."""

from __future__ import annotations

import os
import inspect
import unittest

import protein_ligand_complex_md_simulation as complex_workflow
import protein_md_simulation as protein_workflow
import utils

from .testing_support import WorkingDirectoryTestCase


class WorkingDirectoryUIResetTests(WorkingDirectoryTestCase):
    def test_analysis_filename_defaults_follow_the_selected_replica_in_both_tabs(self):
        import webui

        callbacks = list(webui.blocks.fns.values())
        index_fields = [field for item in callbacks if item.name in ("on_run_pca", "on_run_mmpbsa")
                        for field in item.inputs if field.label == "Index File Name"]
        self.assertCountEqual([field.value for field in index_fields],
                              ["pca_index.ndx", "pca_index.ndx", "mmpbsa_index.ndx"])
        seed_callbacks = [callback for callback in callbacks if callback.fn is utils.analysis_replica_seed]
        self.assertEqual(len(seed_callbacks), 2)
        for callback in seed_callbacks:
            self.assertEqual([field.label for field in callback.inputs],
                             ["Input Trajectory File Name", "Run Input File Name (.tpr)", "Initial Velocity Random Seed (gen-seed)"])
            self.assertEqual(callback.fn("md_42_center.xtc", "md_0.tpr", 0), 42)
            self.assertEqual(callback.fn("md_-1_fit.trr", "md_0.tpr", 0), -1)
            self.assertEqual(callback.fn("custom.xtc", "md_42.tpr", 0), 42)
            self.assertEqual(callback.fn("custom.xtc", "custom.tpr", 7), 7)
            self.assertEqual(callback.fn("nvt_9.trr", "custom.tpr", 0), 9)
            updater, = [item for item in callbacks if item.inputs == callback.outputs
                        and any(getattr(field, "value", None) == "sasa_0.xvg" for field in item.outputs)]
            self.assertTrue(all(field not in updater.outputs for field in index_fields))
            updates = updater.fn(42)
            names = [value for value in updates if value is not None]
            for field, name in zip(updater.outputs[:len(names)], names, strict=True):
                self.assertEqual(field.value, name.replace("_42.", "_0."))
            self.assertIn("SASA_42.csv", names)
            self.assertEqual(names.count("pca_2dproj_42.xvg"), 2)  # PCA output and FEL input
            if "Protein_RMSD_42.csv" not in names:
                self.assertIn("RMSD_42.csv", names)
                self.assertIn("Minimum_distance_42.csv", names)
                self.assertIn("mmpbsa_42.in", names)

        report, = [item for item in callbacks if getattr(item.fn, "__name__", "") == "report_selection"]
        reset, = [item for item in callbacks if item.inputs == report.outputs]
        self.assertEqual(reset.fn(report.fn("FINAL_RESULTS_MMPBSA_7.dat", 42))[:2],
                         ["MMPBSA_binding_energy_7.csv", "MMPBSA_residue_contribution_7.csv"])

    def test_protein_analysis_retains_the_manually_selected_replica_after_an_export(self):
        for stem in ("md_0", "md_1"):
            for extension in (".gro", ".tpr", "_fit.xtc"):
                with open(self.path(stem + extension), "w"):
                    pass
        callback = protein_workflow.on_file_list_change
        fields = dict.fromkeys(inspect.signature(callback).parameters)
        fields.update(working_directory_path=self.working_directory_path,
                      prod_md_run_input_file_name="md_0.tpr", fit_backbone_output_traj_file_name="md_0_fit.xtc",
                      selected_analysis_inputs=protein_workflow.on_select_analysis_inputs(
                          self.working_directory_path, "md_1.gro", "md_1_fit.xtc", "md_1.tpr"))
        updates = callback(**fields)
        self.assertEqual([updates[i]["value"] for i in (30, 31, 34)],
                         ["md_1.gro", "md_1_fit.xtc", "md_1.tpr"])

    def test_changing_seed_refreshes_both_workflows_without_selecting_another_replica(self):
        import gradio as gr
        import webui

        config = webui.blocks.get_config_file()
        changes = [dep for dep in config["dependencies"] if dep["api_name"].startswith("replica_file_names")]
        self.assertEqual(len(changes), 2)
        for name in ("nvt_0.mdp", "nvt_0.tpr", "nvt_0.gro", "md_0.cpt",
                     "npt_42.gro", "md_42.tpr", "md_42.cpt", "md_42.xtc"):
            with open(self.path(name), "w"):
                pass
        for change in changes:
            fields = [webui.blocks.blocks[i] for i in change["outputs"]]
            self.assertEqual(tuple(field.value for field in fields), utils.replica_file_names(0))
            refresh, = [dep for dep in config["dependencies"] if dep["trigger_after"] == change["id"]]
            callback = webui.blocks.fns[refresh["id"]].fn
            self.assertEqual(callback(None), gr.skip())
            values = {i: webui.blocks.blocks[i].value for i in refresh["inputs"]}
            values[refresh["inputs"][0]] = self.working_directory_path
            values.update(zip(change["outputs"], utils.replica_file_names(42)))
            updates = callback(*(values[i] for i in refresh["inputs"]))
            selected = dict(zip(refresh["outputs"], updates))
            def selection(action, argument):
                handler, = [fn for fn in webui.blocks.fns.values()
                            if getattr(fn.fn, "__module__", None) == callback.__module__
                            and fn.fn.__name__ == action]
                return selected[handler.inputs[argument]._id]["value"]
            self.assertIsNone(selection("on_generate_nvt_equilibration_tpr_file", 3))
            self.assertIsNone(selection("on_run_nvt_equilibration", 1))
            self.assertIsNone(selection("on_generate_npt_equilibration_tpr_file", 1))
            self.assertEqual(selection("on_generate_prod_md_tpr_file", 1), "npt_42.gro")
            self.assertEqual(selection("on_run_prod_md", 1), "md_42.tpr")
            self.assertEqual(selection("on_continue_prod_md", 2), "md_42.cpt")
            self.assertEqual(selection("on_make_molecule_whole", 2), "md_42.xtc")

    def assert_file_browser_is_cleared(self, reset: tuple) -> None:
        """The common prefix covers every action tied to a selected file."""
        self.assertEqual(reset[:3], (None, None, None))
        for index in (3, 4, 9, 11):
            self.assertFalse(reset[index]["interactive"])
        for index in (5, 6, 7, 8, 12):
            self.assertEqual(reset[index]["value"], "")

        editor = reset[10]
        self.assertEqual(editor["label"], "Text File Viewer")
        self.assertEqual(editor["value"], "")
        self.assertFalse(editor["interactive"])

    def test_protein_job_reset_clears_file_actions_and_analysis_results(self):
        reset = protein_workflow.on_reset_working_directory_ui()

        self.assertEqual(len(reset), 33)
        self.assert_file_browser_is_cleared(reset)
        for state_index in (13, 15, 17, 19, 21, 23, 25, 27):
            self.assertIsNone(reset[state_index])
            self.assertIsNone(reset[state_index + 1]["value"])
        for button in reset[-4:]:
            self.assertEqual(button["value"], "Start")
            self.assertEqual(button["variant"], "primary")

    def test_complex_job_reset_clears_file_actions_and_analysis_results(self):
        reset = complex_workflow.on_reset_working_directory_ui()

        self.assertEqual(len(reset), 44)
        self.assert_file_browser_is_cleared(reset)
        for state_index in (13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 37):
            self.assertIsNone(reset[state_index])
        for plot_index in (14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 35, 36, 38):
            self.assertIsNone(reset[plot_index]["value"])
        for button in reset[-5:]:
            self.assertEqual(button["value"], "Start")
            self.assertEqual(button["variant"], "primary")

    def test_open_callback_returns_new_job_and_reset_in_one_update(self):
        """Opening and clearing together leaves no interval with a new path and old file."""
        cases = ((protein_workflow, 5), (complex_workflow, 6))
        for module, open_output_count in cases:
            with self.subTest(module=module.__name__):
                result = module.on_open_working_directory_and_reset_ui(
                    self.working_directory_name)
                self.assertEqual(os.path.basename(result[1]), self.working_directory_name)
                self.assertEqual(
                    result[open_output_count:], module.on_reset_working_directory_ui())

    def test_analysis_prefers_the_production_trajectory_when_fit_is_absent(self):
        for name in ("a.xtc", "md.xtc", "z.trr", "md.tpr"):
            with open(self.path(name), "w") as handle:
                handle.write("fixture")

        cases = ((protein_workflow, 31), (complex_workflow, 36))
        for module, analysis_trajectory_index in cases:
            with self.subTest(module=module.__name__):
                values = {
                    name: "unused.txt"
                    for name in inspect.signature(
                        module.on_file_list_change).parameters
                }
                values.update({
                    "working_directory_path": self.working_directory_path,
                    "prod_md_run_input_file_name": "md.tpr",
                    "fit_backbone_output_traj_file_name": "md_fit.xtc",
                })
                update = module.on_file_list_change(
                    **values)[analysis_trajectory_index]

                self.assertEqual(update["value"], "md.xtc")

    def test_analysis_prefers_matching_fit_then_raw_xtc_in_both_workflows(self):
        for name in ("md_0_fit.xtc", "md_4.tpr", "md_4_center.xtc", "md_4.xtc"):
            with open(self.path(name), "w"):
                pass
        for module, index in ((protein_workflow, 31), (complex_workflow, 36)):
            callback = module.on_file_list_change
            fields = dict.fromkeys(inspect.signature(callback).parameters)
            fields.update(working_directory_path=self.working_directory_path,
                          prod_md_run_input_file_name="md_4.tpr",
                          fit_backbone_output_traj_file_name="md_0_fit.xtc")
            self.assertEqual(callback(**fields)[index]["value"], "md_4.xtc")
            with open(self.path("md_4_fit.xtc"), "w"):
                pass
            self.assertEqual(callback(**fields)[index]["value"], "md_4_fit.xtc")
            fields["selected_analysis_inputs"] = module.on_select_analysis_inputs(
                self.working_directory_path, None, "md_4_center.xtc", "md_4.tpr")
            self.assertEqual(callback(**fields)[index]["value"], "md_4_center.xtc")
            os.unlink(self.path("md_4_fit.xtc"))

    def test_imported_production_xtcs_prefer_fitted_even_without_a_tpr(self):
        trajectories = ["em.trr", "md_7.xtc", "md_7_fit.xtc"]
        self.assertEqual(utils.default_analysis_trajectory(trajectories, None), "md_7_fit.xtc")
        self.assertEqual(utils.default_analysis_trajectory(trajectories[:-1], None), "md_7.xtc")

    def test_complex_analysis_keeps_selected_run_after_file_refresh(self):
        for name in ("md_0", "md_1", "em"):
            for suffix in (".tpr", ".gro", "_fit.xtc" if name != "em" else ".trr"):
                with open(self.path(name + suffix), "w") as handle:
                    handle.write("fixture")
        os.utime(self.path("md_0.tpr"), (1, 1))
        callback = complex_workflow.on_file_list_change
        values = {name: None for name in inspect.signature(callback).parameters}
        values.update(working_directory_path=self.working_directory_path,
                      prod_md_run_input_file_name="md.tpr")
        initial = callback(**values)
        self.assertEqual([initial[i]["value"] for i in (35, 36, 39)],
                         ["md_1.gro", "md_1_fit.xtc", "md_1.tpr"])
        # A centered trajectory stays available alongside the preferred fitted XTC.
        with open(self.path("md_center.xtc"), "wb"):
            pass
        values["center_protein_output_traj_file_name"] = "md_center.xtc"
        self.assertEqual(callback(**values)[36]["value"], "md_1_fit.xtc")
        with open(self.path("md_1_center.xtc"), "wb"):
            pass
        self.assertEqual(callback(**values)[36]["value"], "md_1_fit.xtc")
        values["selected_analysis_inputs"] = complex_workflow.on_select_analysis_inputs(
            self.working_directory_path, "md_0.gro", "md_0_fit.xtc", "md_0.tpr", None)
        refresh = callback(**values)
        self.assertEqual([refresh[i]["value"] for i in (35, 36, 39)],
                         ["md_0.gro", "md_0_fit.xtc", "md_0.tpr"])

    def test_rmsd_and_rmsf_ui_callbacks_pass_the_analysis_tpr(self):
        import webui

        config = webui.blocks.get_config_file()
        components = {component["id"]: component
                      for component in config["components"]}
        analyses = [
            dependency for dependency in config["dependencies"]
            if dependency["api_name"].startswith(
                ("on_analyze_rmsd", "on_analyze_rmsf"))
        ]

        self.assertEqual(len(analyses), 4)
        for dependency in analyses:
            self.assertEqual(len(dependency["inputs"]), 4)
            tpr_component = components[dependency["inputs"][-1]]
            self.assertEqual(
                tpr_component["props"]["label"], "Run Input File Name (.tpr)")


class ProcessTimerLifecycleTests(WorkingDirectoryTestCase):
    def completion_state(self) -> utils.ProcessStateDict:
        state = utils.ProcessStateDict()
        with state["lock"]:
            state.update({
                "working_directory": os.path.realpath(self.working_directory_path),
                "completion_status": "Run completed successfully.",
                "completion_color": "green",
                "completion_pending": True,
            })
        return state

    def test_timer_runs_only_for_a_live_process_or_pending_completion(self):
        for module in (protein_workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                state = utils.ProcessStateDict()
                self.assertFalse(module._process_timer_update(state)["active"])

                with state["lock"]:
                    state["running"] = True
                self.assertTrue(module._process_timer_update(state)["active"])

                with state["lock"]:
                    state["running"] = False
                    state["completion_pending"] = True
                self.assertTrue(module._process_timer_update(state)["active"])

    def test_completion_tick_consumes_notice_and_disables_timer(self):
        for module in (protein_workflow, complex_workflow):
            with self.subTest(module=module.__name__):
                state = self.completion_state()
                files, status, button, timer = \
                    module._sync_process_state_with_timer(
                        self.working_directory_path, state)

                self.assertEqual(files, [])
                self.assertIn("completed successfully", status)
                self.assertEqual(button["value"], "Start")
                self.assertFalse(timer["active"])

                shared = module._sync_shared_process_state_with_timer(
                    self.working_directory_path, self.completion_state())
                self.assertEqual(shared[2]["value"], "Start")
                self.assertEqual(shared[3]["value"], "Start")
                self.assertFalse(shared[4]["active"])

    def test_ui_uses_inactive_self_stopping_timers_without_duplicate_pollers(self):
        import webui

        config = webui.blocks.get_config_file()
        components = {component["id"]: component
                      for component in config["components"]}
        timer_ids = {
            component_id for component_id, component in components.items()
            if component["type"] == "timer"
        }

        # Protein has NVT/NPT/production; complex adds MM-PBSA. Initial and
        # continuation production controls deliberately share one poller.
        self.assertEqual(len(timer_ids), 7)
        self.assertTrue(all(
            components[timer_id]["props"]["active"] is False
            for timer_id in timer_ids
        ))

        ticks = [
            dependency for dependency in config["dependencies"]
            if any(target_id in timer_ids and event == "tick"
                   for target_id, event in dependency["targets"])
        ]
        self.assertEqual(len(ticks), len(timer_ids))
        self.assertEqual(
            {target_id for dependency in ticks
             for target_id, event in dependency["targets"]
             if event == "tick"},
            timer_ids,
        )
        self.assertEqual(len({tuple(dependency["inputs"])
                              for dependency in ticks}), len(timer_ids))
        for dependency in ticks:
            timer_id = next(target_id for target_id, event in dependency["targets"]
                            if event == "tick")
            self.assertIn(timer_id, dependency["outputs"])

        activations = [
            dependency for dependency in config["dependencies"]
            if dependency["api_name"].startswith("_process_timer_update")
        ]
        self.assertEqual(len(activations), 9)
        self.assertTrue(all(dependency["queue"] is False
                            for dependency in activations))
        self.assertTrue(all(dependency["outputs"][0] in timer_ids
                            for dependency in activations))


if __name__ == "__main__":
    unittest.main()
