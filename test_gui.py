"""Tests for the standalone, container-local MicroICS GUI."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
import zipfile
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import tifffile

import gui.app as app
import gui.execution as execution
from gui.app import (
    Handler,
    delete_job,
    preflight_error,
    receive_upload,
    reset_pipeline,
    runtime,
    start_pipeline,
    state,
    validate_config,
    write_results_zip,
    write_run_summary,
)
from gui.execution import ExecutionStep, build_execution_steps, create_job, job_paths


@contextmanager
def temporary_jobs_root():
    with tempfile.TemporaryDirectory() as temporary_directory:
        jobs_root = Path(temporary_directory) / "jobs"
        with patch.object(execution, "JOBS_ROOT", jobs_root), patch.object(app, "JOBS_ROOT", jobs_root):
            yield jobs_root


def upload_handler(name: str, contents: bytes, job_id: str = ""):
    headers = {"X-Upload-Name": name, "Content-Length": str(len(contents))}
    if job_id:
        headers["X-Job-ID"] = job_id
    return SimpleNamespace(headers=headers, rfile=io.BytesIO(contents))


def labelled_image_name() -> str:
    return "01012026_s_Lm_st_L1_p_C01_pos001_tm_24_ch_Syto9_z_21.tif"


def training_table() -> bytes:
    return b"sampleName\tlabel\tfeature\n01012026--s--Lm--st--L1--p--C01--pos001--tm--24--ch--Syto9--z--21\tL1\t1\n"


class TestSegmentationWorkflow(unittest.TestCase):
    def test_training_merges_uploaded_tables_by_sample_name(self):
        with temporary_jobs_root():
            paths = create_job()
            primary = pd.DataFrame({"sampleName": ["a", "b"], "label": ["A", "B"], "RawIntensityMean": [1, 2]})
            primary.to_csv(paths.feature_files / "primary.tsv", sep="\t", index=False)
            extra = pd.DataFrame({"sampleName": ["b", "a"], "assay": [20, 10]})
            extra.to_excel(paths.feature_files / "additional.xlsx", index=False)
            config = validate_config(
                {
                    "job_id": paths.job_id,
                    "workflow": "train",
                    "feature_file": "primary.tsv",
                    "additional_feature_file": "additional.xlsx",
                }
            )
            report = app.preflight_config(config)
            self.assertTrue(report["ok"], report)
            self.assertEqual(report["features"]["features_read"], 2)
            self.assertEqual(report["features"]["external_feature_names"], ["assay"])
            staged = execution.stage_training_features(config)
            merged = pd.read_csv(staged, sep="\t")
            self.assertEqual(merged["sampleName"].tolist(), ["a", "b"])
            self.assertEqual(merged["assay"].tolist(), [10, 20])
            self.assertEqual(merged["label"].tolist(), ["A", "B"])
            self.assertEqual(merged["RawIntensityMean"].tolist(), [1, 2])
            self.assertIn(str(staged), build_execution_steps(config)[0].commands[0])
            pd.testing.assert_frame_equal(pd.read_csv(paths.feature_files / "primary.tsv", sep="\t"), primary)

    def test_training_preflight_rejects_unsafe_table_merges(self):
        with temporary_jobs_root():
            paths = create_job()
            pd.DataFrame({"sampleName": ["a", "b"], "label": ["A", "B"], "feature": [1, 2]}).to_csv(
                paths.feature_files / "primary.tsv", sep="\t", index=False
            )
            cases = [
                ({"sampleName": ["a", "a"], "assay": [1, 2]}, "duplicate sampleName"),
                ({"sampleName": ["a"], "assay": [1]}, "1 missing"),
                ({"sampleName": ["a", "b", "c"], "assay": [1, 2, 3]}, "1 extra"),
                ({"sampleName": ["a", None], "assay": [1, 2]}, "missing sampleName"),
                ({"sampleName": ["a", "b"], "feature": [1, 2]}, "overlap"),
                ({"sampleName": ["a", "b"], "label": ["B", "A"], "assay": [1, 2]}, "conflicting label"),
                ({"sampleName": ["a", "b"], "assay": ["bad", 2]}, "Could not parse"),
                ({"sampleName": ["a", "b"]}, "requires numeric feature"),
                ({"assay": [1, 2]}, "requires sampleName"),
            ]
            for data, error in cases:
                with self.subTest(error=error):
                    pd.DataFrame(data).to_csv(paths.feature_files / "additional.csv", index=False)
                    config = validate_config(
                        {
                            "job_id": paths.job_id,
                            "workflow": "train",
                            "feature_file": "primary.tsv",
                            "additional_feature_file": "additional.csv",
                        }
                    )
                    report = app.preflight_config(config)
                    self.assertFalse(report["ok"])
                    self.assertIn(error, str(report["features"]["errors"]))
                    self.assertFalse((paths.results / "datafile.tsv").exists())

    def test_preprocessing_and_threshold_source_survive_execution_and_provenance(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.training_images / "sample.tif").touch()
            config = validate_config(
                {
                    "job_id": paths.job_id,
                    "threshold_from": "substratum",
                    "substratum_slices": 2,
                    "minimum_object_volume_um3": "0,025",
                }
            )
            environment = execution.execution_environment(config)
            self.assertEqual(environment["IMAGINE_THRESHOLD_FROM"], "substratum")
            self.assertEqual(environment["IMAGINE_SUBSTRATUM_SLICES"], "2")
            self.assertEqual(environment["IMAGINE_MIN_OBJECT_VOLUME_UM3"], "0.025")
            saved = config["feature_generation_settings"]
            self.assertEqual(saved["feature_schema_version"], 4)
            self.assertEqual(saved["threshold_from"], "substratum")

    def test_old_schema_model_requires_original_table_or_retraining(self):
        with temporary_jobs_root():
            model_paths = create_job()
            (model_paths.results / "models").mkdir()
            (model_paths.results / "models" / "rf_model.joblib").touch()
            app.write_job_metadata(model_paths.job_id, feature_generation_settings={"segmentation_version": 2, "feature_schema_version": 3})
            paths = create_job()
            (paths.inference_images / "sample.tif").touch()
            with self.assertRaisesRegex(ValueError, "retraining.*original precomputed"):
                validate_config({"job_id": paths.job_id, "workflow": "inference", "model_job_id": model_paths.job_id})

    def test_manual_cutoff_is_propagated_to_execution(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.training_images / labelled_image_name()).touch()
            config = validate_config(
                {"job_id": paths.job_id, "threshold_method": "otsu", "threshold_value": 0.78, "threshold_scale": "uint8"}
            )
            environment = execution.execution_environment(config)
            self.assertEqual(environment["IMAGINE_SEGMENTATION_APPROACH"], "manual")
            self.assertEqual(environment["IMAGINE_THRESHOLD_VALUE"], "0.78")
            self.assertEqual(environment["IMAGINE_THRESHOLD_MODE"], "comstat2")

    def test_qc_only_is_additional_work_on_uploaded_images(self):
        with temporary_jobs_root():
            paths = create_job()
            image = paths.training_images / "sample.tif"
            tifffile.imwrite(image, np.zeros((3, 4, 5), dtype=np.uint8), photometric="minisblack")
            config = validate_config({"job_id": paths.job_id, "qc_only": True})
            report = app.preflight_config(config)
            self.assertTrue(report["ok"], report)
            steps = build_execution_steps(config)
            self.assertEqual([step.step_id for step in steps], ["segmentation"])
            self.assertIn("--qc-only", steps[0].commands[0])

    def test_mask_dimensions_fail_before_execution(self):
        with temporary_jobs_root():
            paths = create_job()
            tifffile.imwrite(paths.inference_images / "sample.tif", np.zeros((3, 4, 5), dtype=np.uint8), photometric="minisblack")
            tifffile.imwrite(paths.masks / "sample_mask.tif", np.zeros((3, 4, 4), dtype=np.uint8), photometric="minisblack")
            config = validate_config({"job_id": paths.job_id, "workflow": "features_unlabelled", "segmentation_approach": "import"})
            report = app.preflight_config(config)
            self.assertFalse(report["ok"])
            self.assertIn("mask dimensions", app.preflight_error(report))

    def test_explicit_2d_does_not_accept_a_stack(self):
        with temporary_jobs_root():
            paths = create_job()
            tifffile.imwrite(paths.inference_images / "sample.tif", np.zeros((3, 4, 5), dtype=np.uint8), photometric="minisblack")
            config = validate_config({"job_id": paths.job_id, "workflow": "features_unlabelled", "image_dimension": "2d"})
            self.assertEqual(config["feature_groups"], ["2d", "intensity", "geometry"])
            self.assertFalse(app.preflight_config(config)["ok"])

    def test_inference_restores_training_settings_and_current_masks_directory(self):
        with temporary_jobs_root():
            model_paths = create_job()
            (model_paths.results / "models").mkdir()
            (model_paths.results / "models" / "rf_model.joblib").touch()
            saved = {
                "feature_schema_version": 4,
                "threshold_from": "substratum",
                "substratum_slices": 2,
                "image_dimension": "3d",
                "feature_groups": ["objects"],
                "threshold_method": "otsu",
                "segmentation_approach": "manual",
                "threshold_scale": "uint8",
                "threshold_value": 100,
                "voxel_size_x": 2.0,
            }
            app.write_job_metadata(model_paths.job_id, feature_generation_settings=saved)
            paths = create_job()
            (paths.inference_images / "sample.tif").touch()
            config = validate_config({"job_id": paths.job_id, "workflow": "inference", "model_job_id": model_paths.job_id})
            self.assertEqual(config["threshold_value"], 100)
            self.assertEqual(config["threshold_from"], "substratum")
            self.assertEqual(config["substratum_slices"], 2)
            self.assertEqual(config["feature_groups"], ["objects"])
            self.assertEqual(config["voxel_size_x"], 2.0)
            self.assertEqual(config["masks_dir"], str(paths.masks))

    def test_training_table_does_not_use_image_settings_upload(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.feature_files / "training.tsv").write_bytes(training_table())
            config = validate_config({"job_id": paths.job_id, "workflow": "train", "feature_file": "training.tsv"})
            self.assertIsNone(config["feature_generation_settings"])
            self.assertNotIn("feature_settings_file", config)

    def test_qc_rerun_removes_stale_plots_and_preserves_training_provenance(self):
        with temporary_jobs_root():
            paths = create_job()
            outputs = paths.results / "feature_generator"
            outputs.mkdir()
            stale = outputs / "sample_threshold_curve.png"
            stale.write_bytes(b"old plot")
            provenance = paths.results / "feature_generation_settings.json"
            provenance.write_text('{"threshold_value": 100}')
            config = {"results_dir": str(paths.results), "qc_only": True, "feature_generation_settings": {"threshold_value": 200}}
            app.prepare_generation_outputs(config)
            self.assertFalse(stale.exists())
            self.assertEqual(json.loads(provenance.read_text())["threshold_value"], 100)
            self.assertNotIn("feature_generation_settings", app.settings_metadata(config))

    def test_model_metadata_takes_priority_over_later_job_settings(self):
        with temporary_jobs_root():
            paths = create_job()
            models = paths.results / "models"
            models.mkdir()
            (models / "rf_model.joblib").touch()
            app.joblib.dump(
                {"feature_generation_settings": {"segmentation_version": 2, "threshold_value": 100}}, models / "rf_metadata.joblib"
            )
            app.write_job_metadata(paths.job_id, feature_generation_settings={"threshold_value": 200})
            self.assertEqual(app.model_generation_settings(paths.job_id)["threshold_value"], 100)


class TestJobUploads(unittest.TestCase):
    def test_model_upload_is_stored_as_a_model_job(self):
        with temporary_jobs_root():
            selected = receive_upload(upload_handler("model.joblib", b"model"), "model", {".joblib"}, "model files")
            paths = job_paths(selected["job_id"])
            self.assertEqual((paths.results / "models" / "model.joblib").read_bytes(), b"model")
            self.assertTrue(app.model_jobs())

    def test_delete_job_removes_only_selected_job(self):
        with temporary_jobs_root():
            first = create_job()
            second = create_job()
            delete_job(first.job_id)
            self.assertFalse(first.root.exists())
            self.assertTrue(second.root.exists())

    def test_cleanup_listing_includes_sizes_and_active_job_protection(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.training_images / "image.tif").write_bytes(b"1234")
            (paths.results / "datafile.tsv").write_bytes(b"table")
            original_state, original_runtime = dict(state), dict(runtime)
            try:
                state.update(status="running", job_id=paths.job_id)
                runtime.update(active_job_id=paths.job_id)
                self.assertIsNone(app.list_jobs()[0]["size_bytes"])
                listing = app.list_jobs(include_sizes=True)[0]
                self.assertEqual(listing["size_bytes"], 9)
                self.assertTrue(listing["is_active"])
                with self.assertRaisesRegex(ValueError, "Stop the active job"):
                    delete_job(paths.job_id)
                self.assertTrue(paths.root.exists())
            finally:
                state.clear()
                state.update(original_state)
                runtime.clear()
                runtime.update(original_runtime)

    def test_deleting_displayed_completed_job_resets_state(self):
        with temporary_jobs_root():
            paths = create_job()
            original_state, original_runtime = dict(state), dict(runtime)
            try:
                state.update(status="completed", job_id=paths.job_id)
                runtime.update(active_job_id=None, process=None)
                delete_job(paths.job_id)
                self.assertFalse(paths.root.exists())
                self.assertEqual(app.snapshot(refresh=True)["status"], "idle")
                self.assertIsNone(state["job_id"])
                self.assertIsNone(state["download_url"])
            finally:
                state.clear()
                state.update(original_state)
                runtime.clear()
                runtime.update(original_runtime)

    def test_jobs_have_isolated_input_work_and_output_directories(self):
        with temporary_jobs_root():
            first = create_job()
            second = create_job()

            self.assertNotEqual(first.job_id, second.job_id)
            self.assertTrue(first.training_images.is_dir())
            self.assertTrue(first.work.is_dir())
            self.assertTrue(first.output.is_dir())
            self.assertNotEqual(first.root, second.root)

    def test_upload_strips_path_components_and_stays_in_job(self):
        with temporary_jobs_root():
            selected = receive_upload(upload_handler("../../../etc/escape.tif", b"TIFF"), "training")
            paths = job_paths(selected["job_id"])
            destination = paths.training_images / selected["file"]

            self.assertEqual(selected["file"], "escape.tif")
            self.assertEqual(destination.read_bytes(), b"TIFF")
            self.assertEqual(destination.resolve().parent, paths.training_images.resolve())


class TestRunSummary(unittest.TestCase):
    def test_summary_records_parameters_validation_and_outcome(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(state, {"started_at": "2026-09-25T12:00:00Z"}):
            config = {
                "job_id": "a" * 32,
                "workflow": "features_labelled",
                "results_dir": directory,
                "voxel_size_x": 0.21,
            }
            write_run_summary(config, "completed", finished_at="2026-09-25T12:01:00Z", validation={"ok": True})
            summary = json.loads((Path(directory) / "run_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["parameters"]["voxel_size_x"], 0.21)
            self.assertTrue(summary["validation"]["ok"])

    def test_excel_upload_stages_a_training_tsv(self):
        with temporary_jobs_root():
            stream = io.BytesIO()
            frame = pd.DataFrame({"sampleName": ["image1", "image2"], "label": ["a", "b"], "measured_area": [1.5, 3.0]})
            frame.to_excel(stream, index=False)
            uploaded = receive_upload(upload_handler("features.xlsx", stream.getvalue()), "feature", {".xlsx"}, "Excel files")
            config = validate_config({"job_id": uploaded["job_id"], "workflow": "train", "feature_file": uploaded["file"]})
            staged = execution.stage_training_features(config)
            pd.testing.assert_frame_equal(pd.read_csv(staged, sep="\t"), frame)

    def test_tiff_and_feature_table_uploads_are_supported(self):
        with temporary_jobs_root():
            image = receive_upload(upload_handler("volume.tiff", b"TIFF"), "inference")
            feature = receive_upload(
                upload_handler("features.tsv", training_table(), image["job_id"]),
                "feature",
                {".tsv", ".txt"},
                "tab-separated files",
            )

            self.assertEqual(image["job_id"], feature["job_id"])
            self.assertEqual(feature["file"], "features.tsv")


class TestDirectExecution(unittest.TestCase):
    def test_feature_generation_plan_calls_pipeline_directly(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.training_images / labelled_image_name()).touch()
            config = validate_config({"workflow": "features_labelled", "job_id": paths.job_id})

            steps = build_execution_steps(config)
            commands = [command for step in steps for command in step.commands]

            self.assertEqual([step.step_id for step in steps], ["features", "validate"])
            self.assertTrue(any(command[0] == "bash" and command[1].endswith("run_analysis.sh") for command in commands))
            self.assertFalse(any(token in {"docker", "compose", "docker-compose"} for command in commands for token in command))

    def test_training_plan_calls_existing_learning_entry_point(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.feature_files / "training.tsv").write_bytes(training_table())
            config = validate_config(
                {
                    "workflow": "train",
                    "job_id": paths.job_id,
                    "feature_file": "training.tsv",
                    "top_features": 12,
                    "tabicl_svd": True,
                    "all_learners": True,
                }
            )

            steps = build_execution_steps(config)

            self.assertEqual([step.step_id for step in steps], ["models", "reports"])
            command = steps[0].commands[0]
            self.assertIn("feature_ranking_lite.py", " ".join(command))
            self.assertIn("--save_models", command)
            self.assertIn("--all_learners", command)
            self.assertIn("--tabicl-svd", command)
            self.assertEqual(command[command.index("--top-features") + 1], "12")
            self.assertNotIn("--replication_unit", command)

    def test_full_plan_validates_generated_features_without_grouped_cv_options(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.training_images / labelled_image_name()).touch()
            (paths.inference_images / "unknown.tif").touch()
            config = validate_config(
                {
                    "workflow": "full",
                    "job_id": paths.job_id,
                    "learner": "rf",
                }
            )

            steps = build_execution_steps(config)
            validation_command = next(step.commands[0] for step in steps if step.step_id == "validate")

            self.assertNotIn("--replication-unit", validation_command)
            self.assertNotIn("--nested-cv", validation_command)

    def test_inference_plan_accepts_precomputed_features_and_prior_models(self):
        with temporary_jobs_root():
            model_paths = create_job()
            models = model_paths.results / "models"
            models.mkdir(parents=True, exist_ok=True)
            (models / "rf_model.joblib").touch()
            paths = create_job()
            (paths.feature_files / "unknown_features.tsv").write_bytes(training_table().replace(b"\tlabel", b"\tprediction_label"))
            config = validate_config(
                {
                    "workflow": "inference",
                    "job_id": paths.job_id,
                    "feature_file": "unknown_features.tsv",
                    "model_job_id": model_paths.job_id,
                }
            )

            steps = build_execution_steps(config)
            command = steps[0].commands[0]

            self.assertEqual([step.step_id for step in steps], ["inference"])
            self.assertIn("inference.py", " ".join(command))
            self.assertIn("--features_file", command)
            self.assertEqual(config["models_dir"], str(models))


class TestDetailedTrainingProgress(unittest.TestCase):
    def test_structured_training_event_advances_within_model_stage(self):
        event = {
            "phase": "Benchmark all features",
            "phase_index": 2,
            "phase_total": 5,
            "completed": 5,
            "total": 20,
            "detail": "Benchmark all features: evaluation 6 of 20 — rf, fold 1/3",
            "sub_total": 10,
        }
        original_state = dict(state)
        original_runtime = dict(runtime)
        try:
            state.update(
                steps=[
                    {"id": "models", "label": "Train and benchmark models", "status": "running", "detail": "Starting"},
                    {"id": "reports", "label": "Create benchmark reports", "status": "pending", "detail": "Waiting"},
                ]
            )
            runtime["progress_context"] = {"model_step_fraction": 0.0}

            app.update_progress("models", f"2026-08-11 12:00:00 {app.PROGRESS_PREFIX}{json.dumps(event)}")

            self.assertEqual(state["steps"][0]["detail"], event["detail"])
            self.assertEqual(state["progress"]["percent"], 12.5)
        finally:
            state.clear()
            state.update(original_state)
            runtime.clear()
            runtime.update(original_runtime)

    def test_verbose_search_fit_updates_detail_and_fraction(self):
        event = {
            "phase": "Benchmark all features",
            "phase_index": 2,
            "phase_total": 5,
            "completed": 5,
            "total": 20,
            "detail": "Benchmark all features: evaluation 6 of 20 — rf, fold 1/3",
            "sub_total": 10,
        }
        original_state = dict(state)
        original_runtime = dict(runtime)
        try:
            state.update(steps=[{"id": "models", "label": "Train models", "status": "running", "detail": "Starting"}])
            runtime["progress_context"] = {"model_step_fraction": 0.0}
            app.update_progress("models", f"{app.PROGRESS_PREFIX}{json.dumps(event)}")
            initial_percent = state["progress"]["percent"]

            app.update_progress("models", "[CV] END max_depth=10, n_estimators=100; total time=1.2s")

            self.assertGreater(state["progress"]["percent"], initial_percent)
            self.assertIn("search fit 1 of 10 complete", state["steps"][0]["detail"])
        finally:
            state.clear()
            state.update(original_state)
            runtime.clear()
            runtime.update(original_runtime)


class TestPreflightFailureDetails(unittest.TestCase):
    def test_preflight_error_lists_exact_section_reasons(self):
        report = {
            "features": {
                "ok": False,
                "errors": ["Required label column is missing", "Could not parse feature columns: texture"],
                "invalid_cells_by_feature": {"texture": 3},
            },
            "ok": False,
        }

        message = preflight_error(report)

        self.assertEqual(
            message,
            "Preflight validation failed:\n"
            "- Features: Required label column is missing\n"
            "- Features: Could not parse feature columns: texture\n"
            "- Features: Feature 'texture' contains 3 non-numeric values",
        )

    def test_preflight_error_lists_invalid_image_filenames(self):
        report = {
            "images": {
                "ok": False,
                "invalid_images": 2,
                "invalid_filenames": ["bad-one.tif", "bad-two.tif"],
                "message": "Validated 0 of 2 image filenames",
            },
            "ok": False,
        }

        message = preflight_error(report)

        self.assertIn("- Images: Invalid image filename: bad-one.tif", message)
        self.assertIn("- Images: Invalid image filename: bad-two.tif", message)


class TestResultsAndRecovery(unittest.TestCase):
    def test_training_start_does_not_wait_for_feature_preflight(self):
        with temporary_jobs_root():
            paths = create_job()
            (paths.feature_files / "training.tsv").write_bytes(training_table())
            release_pipeline = threading.Event()
            original_state = dict(state)
            original_runtime = dict(runtime)

            def hold_background_job(_config, _job_id):
                release_pipeline.wait(timeout=2)

            try:
                state["status"] = "idle"
                with patch("gui.app.preflight_config") as preflight, patch("gui.app.run_pipeline", side_effect=hold_background_job):
                    started, error = start_pipeline({"workflow": "train", "job_id": paths.job_id, "feature_file": "training.tsv"})

                self.assertTrue(started)
                self.assertIsNone(error)
                self.assertEqual(state["status"], "starting")
                self.assertEqual(state["progress"]["label"], "Validating inputs")
                self.assertTrue(state["progress"]["indeterminate"])
                preflight.assert_not_called()
            finally:
                release_pipeline.set()
                thread = runtime.get("thread")
                if thread:
                    thread.join(timeout=2)
                state.clear()
                state.update(original_state)
                runtime.clear()
                runtime.update(original_runtime)

    def test_job_output_is_downloadable_as_zip(self):
        with temporary_jobs_root():
            paths = create_job()
            result = paths.results / "datafile.tsv"
            result.write_text("sampleName\tfeature\nA\t1\n", encoding="utf-8")

            archive = io.BytesIO()
            write_results_zip(paths.output, archive)

            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(bundle.namelist(), ["results/datafile.tsv"])

    def test_zip_stream_supports_zip64_without_seeking_or_disk_cache(self):
        class Stream:
            def __init__(self):
                self.data = bytearray()

            def write(self, chunk):
                self.data.extend(chunk)
                return len(chunk)

            def flush(self):
                pass

        with temporary_jobs_root():
            paths = create_job()
            payload = bytes(range(256)) * 32
            (paths.results / "stack.tif").write_bytes(payload)
            stream = Stream()
            with patch.object(zipfile, "ZIP64_LIMIT", 1024):
                write_results_zip(paths.output, stream)
            with zipfile.ZipFile(io.BytesIO(stream.data)) as bundle:
                self.assertEqual(bundle.read("results/stack.tif"), payload)
                self.assertGreaterEqual(bundle.getinfo("results/stack.tif").extract_version, 45)
                self.assertIsNone(bundle.testzip())
            self.assertEqual(list(paths.work.iterdir()), [])

    def test_failed_subprocess_marks_job_failed_without_raising(self):
        with temporary_jobs_root():
            paths = create_job()
            config = {
                "job_id": paths.job_id,
                "workflow": "features_labelled",
                "training_images": str(paths.training_images),
                "inference_images": str(paths.inference_images),
                "results_dir": str(paths.results),
                "inference_output": str(paths.inference_output),
                "inference_work_dir": str(paths.work / "inference"),
                "feature_file": "",
                "models_dir": str(paths.results / "models"),
                "workers": 1,
                "top_features": 1,
                "learner": "rf",
                "all_learners": False,
                "correlation_threshold": 0.8,
                "voxel_size_x": 0.13,
                "voxel_size_y": 0.13,
                "voxel_size_z": 0.5,
            }
            failure = ExecutionStep("features", "Expected failure", ((sys.executable, "-c", "raise SystemExit(7)"),))
            original_state = dict(state)
            original_runtime = dict(runtime)
            try:
                state.update(status="starting", job_id=paths.job_id, steps=[], logs=[], artifacts=[], error=None)
                runtime.update(active_job_id=paths.job_id, stop_requested=False)
                with (
                    patch("gui.app.build_execution_steps", return_value=[failure]),
                    patch("gui.app.preflight_config", return_value={"ok": True}),
                ):
                    app.run_pipeline(config, paths.job_id)

                self.assertEqual(state["status"], "failed")
                self.assertIn("exit code 7", state["error"])
            finally:
                state.clear()
                state.update(original_state)
                runtime.clear()
                runtime.update(original_runtime)

    def test_reset_terminates_only_the_active_subprocess(self):
        process = object()
        original_state = dict(state)
        original_runtime = dict(runtime)
        try:
            state.update(status="running", job_id=None, steps=[{"id": "features"}], logs=["working"])
            runtime.update(process=process, active_job_id=None, stop_requested=False)
            with patch("gui.app.terminate_process") as terminate:
                self.assertTrue(reset_pipeline())
            terminate.assert_called_once_with(process, force=True)
            self.assertEqual(state["status"], "idle")
        finally:
            state.clear()
            state.update(original_state)
            runtime.clear()
            runtime.update(original_runtime)


class TestHTTPAndImage(unittest.TestCase):
    def test_health_endpoint_reports_ok(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/health") as response:
                self.assertEqual(response.status, 200)
                self.assertEqual(json.load(response), {"status": "ok"})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_download_sends_headers_before_building_zip_and_keeps_results(self):
        with temporary_jobs_root():
            paths = create_job()
            result = paths.results / "datafile.tsv"
            result.write_bytes(b"sampleName\tfeature\nA\t1\n")
            release = threading.Event()
            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            original = app.write_results_zip

            def delayed_write(output, target):
                if not release.wait(timeout=5):
                    raise RuntimeError("Headers were not received before ZIP generation")
                original(output, target)

            try:
                url = f"http://127.0.0.1:{server.server_port}/api/jobs/{paths.job_id}/download"
                with patch("gui.app.write_results_zip", side_effect=delayed_write):
                    with urllib.request.urlopen(url, timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers["Content-Type"], "application/zip")
                        self.assertIn(paths.job_id, response.headers["Content-Disposition"])
                        release.set()
                        data = response.read()
                with zipfile.ZipFile(io.BytesIO(data)) as bundle:
                    self.assertEqual(bundle.read("results/datafile.tsv"), result.read_bytes())
                    self.assertIsNone(bundle.testzip())
                # A repeat download must not reuse or create an archive.
                with urllib.request.urlopen(url, timeout=3) as response:
                    with zipfile.ZipFile(io.BytesIO(response.read())) as bundle:
                        self.assertIsNone(bundle.testzip())
                self.assertEqual(list(paths.work.iterdir()), [])
                self.assertTrue(result.exists())
                with self.assertRaises(urllib.error.HTTPError) as missing:
                    urllib.request.urlopen(url.replace(paths.job_id, "0" * 32), timeout=3)
                self.assertEqual(missing.exception.code, 404)
            finally:
                release.set()
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_dockerfile_launches_one_self_contained_gui(self):
        repository = Path(__file__).parent
        dockerfile = (repository / "Dockerfile").read_text(encoding="utf-8")
        compose = (repository / "docker-compose.yml").read_text(encoding="utf-8")
        backend = (repository / "gui" / "app.py").read_text(encoding="utf-8")

        self.assertIn("COPY . /opt/microics", dockerfile)
        self.assertIn("EXPOSE 8765", dockerfile)
        self.assertIn('"--host", "0.0.0.0"', dockerfile)
        self.assertIn("MICROICS_DATA_ROOT=/data", dockerfile)
        self.assertNotIn("docker compose", backend.lower())
        self.assertNotIn('subprocess.run(["docker"', backend)
        self.assertEqual(compose.count("services:"), 1)
        self.assertNotIn("/var/run/docker.sock", compose)

    def test_browser_interface_uses_uploads_jobs_and_zip_downloads(self):
        repository = Path(__file__).parent
        html = (repository / "gui" / "index.html").read_text(encoding="utf-8")
        javascript = (repository / "gui" / "app.js").read_text(encoding="utf-8")

        self.assertIn('accept=".tif,.tiff,image/tiff"', html)
        self.assertIn('id="modelJob"', html)
        self.assertIn('id="downloadButton"', html)
        self.assertIn('id="resultDelivery"', html)
        self.assertIn("browser's configured download location", html)
        self.assertNotIn("Results folder", html)
        self.assertNotIn("Choose folder", html)
        self.assertIn("X-Job-ID", javascript)
        self.assertIn("download_url", javascript)
        self.assertNotIn("await post('/api/preflight'", javascript)
        self.assertIn("setFormMessage(nextState.error", javascript)
        self.assertIn("'is-error'", javascript)
        self.assertIn("progressBar.classList.toggle('is-indeterminate'", javascript)
        self.assertIn("Preflight check in progress", javascript)
        self.assertLess(javascript.index("status: 'starting'"), javascript.index("renderState(await post('/api/run'"))
        self.assertIn('id="copyLogButton"', html)
        self.assertIn('aria-label="Copy job log"', html)
        self.assertIn("navigator.clipboard?.writeText", javascript)
        self.assertIn("fallbackCopyText", javascript)
        self.assertIn("event.stopPropagation()", javascript)
        self.assertNotIn('value="plate"', html)
        self.assertIn("Unit of replication", html)


if __name__ == "__main__":
    unittest.main()
