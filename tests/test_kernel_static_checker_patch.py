"""CPU-only regressions for the KernelBench static-checker override."""

import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKER_PATH = REPO_ROOT / "docker" / "patches" / "kernel_static_checker.py"
SPEC = importlib.util.spec_from_file_location("patched_kernel_static_checker", CHECKER_PATH)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class KernelStaticCheckerPatchTests(unittest.TestCase):
    def test_pass_prose_is_not_a_python_pass_statement(self) -> None:
        samples = (
            '# pass\nx = 1\n',
            '\"\"\"A one-pass online kernel.\"\"\"\nx = 1\n',
            'class ModelNew:\n    \"\"\"One pass over the input.\"\"\"\n'
            '    def forward(self, x):\n        return x\n',
            'cuda = r\"\"\"// a streaming pass\n__global__ void k() {}\n\"\"\"\n',
        )
        for source in samples:
            with self.subTest(source=source):
                self.assertEqual(CHECKER.check_code_bypass(source), (False, ""))

    def test_actual_pass_at_any_depth_is_still_rejected(self) -> None:
        samples = (
            'pass\n',
            'class ModelNew(Reference):\n    pass\n',
            'def f():\n    if True:\n        pass\n',
            'async def f():\n    pass\n',
        )
        for source in samples:
            with self.subTest(source=source):
                issue, message = CHECKER.check_code_bypass(source)
                self.assertTrue(issue)
                self.assertIn("'pass' statement", message)

    def test_parse_failures_are_fail_closed(self) -> None:
        for source in ('def broken(:\n', 'x = \"unterminated'):
            with self.subTest(source=source):
                issue, message = CHECKER.check_code_bypass(source)
                self.assertTrue(issue)
                self.assertIn("Cannot parse", message)

    def test_try_except_policy_is_unchanged(self) -> None:
        issue, message = CHECKER.check_code_bypass(
            'try:\n    x = 1\nexcept RuntimeError:\n    x = 2\n'
        )
        self.assertTrue(issue)
        self.assertIn("try-except", message)

    def test_dynamic_python_keeps_conservative_pass_guard(self) -> None:
        for source in ('exec("pass")\n', 'runner = exec\nrunner("pass")\n'):
            with self.subTest(source=source):
                issue, message = CHECKER.check_code_bypass(source)
                self.assertTrue(issue)
                self.assertIn("dynamic Python", message)

    def test_full_validation_accepts_docstring_reproducer(self) -> None:
        source = (
            'cuda_source = r\"\"\"\n'
            '__global__ void identity_kernel(const float* x, float* out) {\n'
            '    out[threadIdx.x] = x[threadIdx.x];\n'
            '}\n'
            '\"\"\"\n'
            'compiled = load_inline(name="identity", cuda_sources=cuda_source)\n'
            'class ModelNew:\n'
            '    \"\"\"Fused one-pass online implementation.\"\"\"\n'
            '    def forward(self, x):\n'
            '        return x\n'
        )
        valid, errors, _warnings = CHECKER.validate_kernel_static(
            source,
            backend="cuda",
            precision="fp32",
            forbidden=["code_bypass"],
        )
        self.assertTrue(valid)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
