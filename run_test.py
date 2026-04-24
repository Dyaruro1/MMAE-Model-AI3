#!/usr/bin/env python3
"""
Run all unit tests for the MMAE implementation.

Usage
-----
  python run_tests.py           # Run all tests
  python run_tests.py --module losses  # Run tests for one module
"""

import sys
import time
import argparse
import traceback
from typing import List, Tuple


def run_module_test(module_path: str) -> Tuple[bool, str, float]:
    """
    Run the __main__ block of a module as a test.

    Parameters
    ----------
    module_path : str
        Dotted module path (e.g., 'losses.radiative_transfer').

    Returns
    -------
    success : bool
    message : str
    elapsed : float
        Time in seconds.
    """
    t0 = time.time()
    try:
        # Import and run the module's test code
        import importlib
        mod = importlib.import_module(module_path)

        # Look for a _test_* function pattern
        test_fns = [getattr(mod, name) for name in dir(mod)
                     if name.startswith('_test_') and callable(getattr(mod, name))]

        if not test_fns:
            return True, "No test functions found (skipped)", time.time() - t0

        for fn in test_fns:
            fn()

        elapsed = time.time() - t0
        return True, "PASSED", elapsed

    except Exception as e:
        elapsed = time.time() - t0
        tb = traceback.format_exc()
        return False, f"FAILED: {e}\n{tb}", elapsed


def main():
    parser = argparse.ArgumentParser(description='MMAE Test Runner')
    parser.add_argument('--module', type=str, default=None,
                        help='Run tests for a specific module group')
    args = parser.parse_args()

    # All test modules in dependency order
    all_modules = {
        'losses': [
            'losses.radiative_transfer',
            'losses.jacobian_weights',
            'losses.loss_functions',
        ],
        'models': [
            'models.encoders',
            'models.decoders',
            'models.mmae',
        ],
        'data': [
            'data.tigr_loader',
            'data.augmentation',
            'data.modtran_interface',
            'data.dataset',
        ],
        'training': [
            'training.trainer',
        ],
        'evaluation': [
            'evaluation.metrics',
            'evaluation.visualize',
        ],
    }

    if args.module and args.module in all_modules:
        modules_to_test = {args.module: all_modules[args.module]}
    elif args.module:
        # Try as a single module path
        modules_to_test = {'custom': [args.module]}
    else:
        modules_to_test = all_modules

    print("=" * 70)
    print("MMAE — Comprehensive Test Suite")
    print("=" * 70)

    total_pass = 0
    total_fail = 0
    total_skip = 0
    results: List[Tuple[str, bool, str, float]] = []

    for group_name, module_list in modules_to_test.items():
        print(f"\n--- {group_name.upper()} ---")
        for mod_path in module_list:
            print(f"\n  Testing {mod_path}...")
            success, msg, elapsed = run_module_test(mod_path)
            results.append((mod_path, success, msg, elapsed))

            if 'skipped' in msg.lower():
                total_skip += 1
                status = "SKIP"
            elif success:
                total_pass += 1
                status = "PASS"
            else:
                total_fail += 1
                status = "FAIL"

            print(f"  [{status}] {mod_path} ({elapsed:.1f}s)")
            if not success:
                # Print failure details indented
                for line in msg.split('\n'):
                    print(f"    {line}")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"TEST SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Passed:  {total_pass}")
    print(f"  Failed:  {total_fail}")
    print(f"  Skipped: {total_skip}")
    print(f"  Total:   {total_pass + total_fail + total_skip}")
    print(f"{'=' * 70}")

    if total_fail > 0:
        print("\nFAILED TESTS:")
        for mod_path, success, msg, _ in results:
            if not success and 'skipped' not in msg.lower():
                print(f"  ✗ {mod_path}")
        sys.exit(1)
    else:
        print("\n✓ All tests passed!")
        sys.exit(0)


if __name__ == "__main__":
    main()