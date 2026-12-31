"""Tests for the AD micro benchmark script (theme-adapp-1231-1231-59)."""

import json
import os
import sys
import tempfile

import pytest

# Ensure the src and examples directories are in the path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))

import importlib.util

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Load the benchmark module
_bench_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "theme-adapp-1231-1231-59_ad_micro_bench.py")
_bench_module = _load_module("theme_adapp_1231_1231_59_ad_micro_bench", _bench_path)
run_micro_bench = _bench_module.run_micro_bench


class TestAdMicroBench:
    """Tests for the AD micro benchmark."""

    def test_micro_bench_pass(self):
        """Test that the micro benchmark passes with default parameters."""
        result = run_micro_bench(
            L=12.0,
            n_steps=10,
            re=1000.0,
            u_in=0.06,
            rho0=1.0,
            dtype="float64",
            device="cpu",
            fd_h=1e-3,
            rel_err_max=1e-4,
        )
        assert result["verdict"] == "PASS", f"Expected PASS, got {result['verdict']}"
        assert result["rel_err"] < 1e-4, f"Expected rel_err < 1e-4, got {result['rel_err']}"
        assert result["total_s"] < 10.0, f"Expected total_s < 10s, got {result['total_s']}"

    def test_micro_bench_fail_on_strict_threshold(self):
        """Test that the micro benchmark fails with a very strict threshold."""
        result = run_micro_bench(
            L=12.0,
            n_steps=10,
            re=1000.0,
            u_in=0.06,
            rho0=1.0,
            dtype="float64",
            device="cpu",
            fd_h=1e-3,
            rel_err_max=1e-10,
        )
        assert result["verdict"] == "FAIL", f"Expected FAIL, got {result['verdict']}"

    def test_micro_bench_output_schema(self):
        """Test that the output JSON matches the schema."""
        result = run_micro_bench(
            L=12.0,
            n_steps=10,
            re=1000.0,
            u_in=0.06,
            rho0=1.0,
            dtype="float64",
            device="cpu",
            fd_h=1e-3,
            rel_err_max=1e-4,
        )
        required_keys = [
            "case",
            "L",
            "n_steps",
            "re",
            "u_in",
            "rho0",
            "dtype",
            "device",
            "fd_h",
            "rel_err_max",
            "forward_s",
            "backward_s",
            "total_s",
            "cd",
            "ad_grad",
            "fd_grad",
            "rel_err",
            "verdict",
        ]
        for key in required_keys:
            assert key in result, f"Missing key: {key}"

    def test_micro_bench_json_serialization(self):
        """Test that the result can be serialized to JSON."""
        result = run_micro_bench(
            L=12.0,
            n_steps=10,
            re=1000.0,
            u_in=0.06,
            rho0=1.0,
            dtype="float64",
            device="cpu",
            fd_h=1e-3,
            rel_err_max=1e-4,
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(result, f)
            temp_path = f.name
        try:
            with open(temp_path) as f:
                loaded = json.load(f)
            assert loaded == result
        finally:
            os.unlink(temp_path)
