# Test Scripts for Segmentation Algorithms

All test scripts are located in this folder. Each test validates different aspects of the segmentation algorithm.

## Test Scripts

### 1. `test_simple_segmentation.py`
**Purpose**: Basic functionality tests for the simple segmentation algorithm

**Tests**:
- With morphological cleanup enabled
- Without morphological cleanup
- With ROI/Bbox processing

**What it validates**:
- Core algorithm works correctly
- Morphological operations are optional and work
- Bbox/ROI processing works
- Output files are saved correctly

**Run it**:
```bash
python test_simple_segmentation.py
```

---

### 2. `test_max_size_fix.py`
**Purpose**: Validates the fix for spurious object detection

**Background**: 
The original algorithm could create multiple disconnected regions. This test verifies that fix by ensuring only ONE object is segmented regardless of size limits.

**Tests**:
- max_size=1000 vs max_size=100000
- Verifies results are identical

**Expected Result**:
```
✓ All configurations produce IDENTICAL results
✓ Only ONE connected component (the seeded object)
```

**Run it**:
```bash
python test_max_size_fix.py
```

---

### 3. `test_thermal_drone_scenario.py`
**Purpose**: Realistic thermal/IR drone image scenario

**What it simulates**:
- Thermal image with cool background and warm drone
- Thermal noise
- Drone body with wings (multiple connected parts)

**Tests**:
- With 4 different maximum_object_size_in_pixels values
- Verifies consistent results

**Expected Result**:
```
✓ All configurations produce same result (drone segmented)
✓ No spurious thermal noise regions included
```

**Run it**:
```bash
python test_thermal_drone_scenario.py
```

---

### 4. `test_size_filtering.py`
**Purpose**: Validates that size limits work correctly

**Tests** (6 scenarios):
- Normal range: min=1000, max=50000
- Restrictive: min=500, max=5000
- Tight: min=6000, max=10000
- Very restrictive: min=30000, max=50000
- Very tight: min=100, max=2000
- Impossible: min=100, max=100

**What it validates**:
- Objects INSIDE range are kept
- Objects OUTSIDE range are filtered
- Size limits are properly enforced

**Expected Results**:
```
✓ min=1000, max=50000:  7843 pixels (inside) → KEPT
✓ min=500, max=5000:    0 pixels (too large) → FILTERED
✓ min=30000, max=50000: 0 pixels (too small) → FILTERED
```

**Run it**:
```bash
python test_size_filtering.py
```

---

### 5. `test_user_parameters.py`
**Purpose**: Tests the exact parameters the user reported as broken

**User's Original Issue**:
- max=50, min=100 (impossible range)
- Expected: 0 pixels (filtered out)
- Got (before fix): 90 pixels (not filtered!)

**What it validates**:
- The size filtering bug is FIXED
- Parameters now work correctly

**Expected Result**:
```
✓ max=50, min=100: 0 pixels (impossible range correctly filtered)
✓ max=50000, min=100: ~7843 pixels (valid range correctly kept)
```

**Run it**:
```bash
python test_user_parameters.py
```

---

## Running All Tests

Run all tests in sequence:
```bash
for script in test_*.py; do
    echo ""
    echo "========== Running $script =========="
    python "$script"
done
```

Or individually as shown above.

## Expected Output

All tests should produce:
- ✓ SUCCESS messages
- Numerical results that match expectations
- No ✗ FAILED messages
- Test images saved to temporary directories

## Test Coverage

| Feature | Test |
|---------|------|
| Basic segmentation | `test_simple_segmentation.py` |
| Spurious object fix | `test_max_size_fix.py` |
| Real-world scenario | `test_thermal_drone_scenario.py` |
| Size filtering | `test_size_filtering.py` |
| User's parameters | `test_user_parameters.py` |

## Troubleshooting

If a test fails:
1. Check the error message
2. Verify opencv (cv2) is installed
3. Verify numpy is installed
4. Check that algorithm file exists: `../segmentation_algorithms/simple_segmentation.py`
5. Review documentation in `../doc_segmentation_algorithms/`

## Test Infrastructure

All tests create temporary directories for output. Test images are created synthetically and NOT stored permanently - you can safely delete any directories created during testing.

## Adding New Tests

To add a new test:
1. Create `test_new_feature.py` in this folder
2. Follow the pattern of existing tests
3. Import from parent: `from play_with_segmentation import Segmentation`
4. Validate results with clear pass/fail indicators
5. Add documentation to this README

