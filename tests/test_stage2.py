import numpy as np
import pandas as pd
import pytest

from colorimetry.calibration_models import FourPL
from colorimetry.config import InputError
from colorimetry.stage2 import (assign_photos, group_tests, invert, match_hplc, read_hplc, read_order, read_photo_map,
                                tube_means)

ORDER = '촬영 순서,코드,실험,처리군\n' + '\n'.join(
    f'{i},{code},A 응답곡선,{group}' for i, (code, group) in enumerate(
        [('S2-BG-1', 'BG'), ('S2-L1-2', 'L1'), ('S2-NE-1', 'NE'), ('D1', 'C2 (하류)')], 1))


def test_read_order_parses_group_key_and_rejects_bad_tables():
    rows = read_order(ORDER.encode('utf-8-sig'))
    assert [r['code'] for r in rows] == ['S2-BG-1', 'S2-L1-2', 'S2-NE-1', 'D1']
    assert rows[3]['group_key'] == 'C2'
    with pytest.raises(InputError):
        read_order(ORDER.replace('2,S2-L1-2', '3,S2-L1-2').encode())  # order gap
    with pytest.raises(InputError):
        read_order(ORDER.replace('S2-NE-1', 'S2-BG-1').encode())  # duplicate code
    with pytest.raises(InputError):
        read_order('\n'.join(ORDER.splitlines()[:4]).encode())  # odd count


def test_assign_photos_keeps_unassigned_frames_explicit():
    rows = read_order(ORDER.encode())
    names = [f'p{i}.jpg' for i in range(3)]
    assignment, unassigned = assign_photos(rows, names, 1, [])
    assert assignment[1][0]['code'] == 'S2-BG-1' and assignment[1][1]['code'] == 'S2-L1-2'
    assert assignment[2][0]['code'] == 'S2-NE-1' and assignment[2][1]['code'] == 'D1'
    assert unassigned == [0]
    with pytest.raises(InputError):
        assign_photos(rows, names, 2, [])  # not enough photos after the first index


def test_explicit_photo_map_allows_blank_slots_and_requires_every_code_once():
    rows = read_order(ORDER.encode())
    raw = 'photo_index,left_code,right_code\n0,S2-BG-1,-\n1,S2-L1-2,S2-NE-1\n2,-,D1\n'
    assignment, unassigned = read_photo_map(raw.encode('utf-8-sig'), rows, 3)
    assert assignment[0][0]['code'] == 'S2-BG-1' and assignment[0][1] is None
    assert assignment[2][0] is None and assignment[2][1]['code'] == 'D1'
    assert unassigned == []
    with pytest.raises(InputError):  # D1 missing
        read_photo_map(raw.replace('2,-,D1', '2,-,-').encode(), rows, 3)
    with pytest.raises(InputError):  # duplicated code
        read_photo_map(raw.replace('2,-,D1', '2,S2-BG-1,D1').encode(), rows, 3)
    with pytest.raises(InputError):  # unknown code is not guessed
        read_photo_map(raw.replace('2,-,D1', '2,-,D9').encode(), rows, 3)
    with pytest.raises(InputError):  # photo index out of range
        read_photo_map(raw.encode(), rows, 2)


def test_hplc_matching_is_exact_and_uses_acid_equivalent(tmp_path):
    path = tmp_path / 'hplc.csv'
    pd.DataFrame(dict(hplc_id=['L1-2', 'D1', 'V1'], tpa_uM=[1., 0., 0.], mhet_uM=[2., 3., 4.],
                      bhet_uM=[5., 0., 0.])).to_csv(path, index=False)
    table = read_hplc(path)
    assert table.hplus_equivalent_uM.tolist() == [4., 3., 4.]  # 2*TPA + MHET + 0*BHET
    ids = set(table.hplc_id)
    assert match_hplc('S2-L1-2', ids) == 'L1-2' and match_hplc('D1', ids) == 'D1'
    assert match_hplc('U1', ids) is None  # V1 is not silently mapped to U1


def test_invert_censors_instead_of_extrapolating():
    c = np.repeat([0., 40., 80., 160., 320.], 3)
    y = 25 + 25 * c / (c + 100) + np.tile([-.2, 0., .2], 5)
    model = FourPL(c, y)
    entry = dict(model=model, draws=[model] * 10)
    low = invert(entry, float(model.response(np.array([0.]))[0]) - 5)
    high = invert(entry, float(model.response(np.array([320.]))[0]) + 5)
    inside = invert(entry, float(model.response(np.array([80.]))[0]))
    assert low['estimate_uM'] is None and low['boundary'] == -1 and low['censored'].startswith('<')
    assert high['estimate_uM'] is None and high['boundary'] == 1 and high['censored'] == '> 320'
    assert inside['estimate_uM'] == pytest.approx(80., rel=1e-6)
    assert not inside['curve_ci_unbounded']


def test_tube_means_use_tube_as_unit_and_separate_qc_scope():
    result = pd.DataFrame(dict(
        assigned=True, available=True, order=[1, 1, 1, 2, 2, 2], code=['A'] * 3 + ['N'] * 3,
        experiment='x', group='g', group_key=['L1'] * 3 + ['NE'] * 3, device_id=['d1', 'd2', 'd3'] * 2,
        b_star=[30., 31., 32., 25., 26., 27.], qc_pass=[True, False, True, True, True, True],
        delta_vs_control=[4., 5., 6., -1., 0., 1.], hplc_id=None))
    tubes = tube_means(result, 'b_star', {'L1': 'NE', 'NE': 'NE'})
    qc = tubes[tubes.scope.eq('qc_pass_only')].set_index('code')
    diag = tubes[tubes.scope.eq('diagnostic_all_available')].set_index('code')
    assert qc.loc['A', 'n_devices'] == 2 and qc.loc['A', 'metric_mean'] == pytest.approx(31.)
    assert diag.loc['A', 'n_devices'] == 3 and diag.loc['A', 'metric_mean'] == pytest.approx(31.)
    tests = {row['group']: row for row in group_tests(tubes[tubes.scope.eq('diagnostic_all_available')])}
    assert tests['L1']['delta_vs_control'] == pytest.approx(5.) and tests['L1']['n_tubes'] == 1
    assert 'welch_p' not in tests['L1']  # one tube per group is not a replicate test
