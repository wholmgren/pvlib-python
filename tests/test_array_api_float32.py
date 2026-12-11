"""
float32, and devices and libraries without float64.

PyTorch and JAX create float32 arrays by default, and some GPUs, Apple's
among them, have nothing else. An entry of _supported_functions promises
that float32 inputs give float32 results close to those of float64, unless
its ``float32`` gives a reason not to. Functions of Unix seconds need
float64 and say so where there is none.

The tests on Apple's GPU run only where PyTorch finds one.
"""
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pvlib import _array_api as _xa
from pvlib import iam, irradiance, pvsystem, solarposition, tools

from ._supported_functions import (INDEX, SUPPORTED, function,
                                   qualified_name, unix_parameters)
from .test_array_api import _jax, _torch, _restore_jax_x64  # noqa: F401

# float32 has 7 digits; the functions lose at most two of them
RTOL = 5e-5


FLOAT32 = [case for case in SUPPORTED if not unix_parameters(case)]


def _outputs(out):
    return out if isinstance(out, dict) else {'': out}


def _assert_close_to_float64(case, out, to_numpy=np.asarray):
    entry = SUPPORTED[case]
    expected = _outputs(function(case)(
        **{k: np.asarray(v) for k, v in entry.arrays.items()},
        **entry.params))
    out = _outputs(out)
    assert out.keys() == expected.keys()
    for k, values in expected.items():
        actual = to_numpy(out[k])
        assert actual.dtype == np.float32, f'{case} {k}: {actual.dtype}'
        scale = np.nanmax(np.abs(values))
        assert_allclose(actual, values, rtol=RTOL, atol=RTOL * scale,
                        equal_nan=True, err_msg=f'{case} {k}')


def _skip_unpromised(case):
    reason = SUPPORTED[case].float32
    if reason is not True:
        pytest.skip(f'no float32 promised: {reason}')


@pytest.mark.parametrize('case', FLOAT32)
def test_numpy_float32_matches_float64(case):
    _skip_unpromised(case)
    entry = SUPPORTED[case]
    out = function(case)(
        **{k: np.asarray(v, dtype=np.float32)
           for k, v in entry.arrays.items()}, **entry.params)
    _assert_close_to_float64(case, out)


@pytest.mark.parametrize('case', FLOAT32)
def test_torch_float32_matches_float64(case):
    torch = _torch()
    _skip_unpromised(case)
    entry = SUPPORTED[case]
    out = function(case)(
        **{k: torch.tensor(v, dtype=torch.float32)
           for k, v in entry.arrays.items()}, **entry.params)
    _assert_close_to_float64(case, out, lambda x: x.numpy())


def test_user_guide_lists_the_functions_without_float32():
    import pathlib
    import re
    guide = (pathlib.Path(__file__).parents[1] / 'docs' / 'sphinx' / 'source'
             / 'user_guide' / 'modeling_topics' / 'array_libraries.rst')
    if not guide.exists():
        pytest.skip('the docs are not here')
    section = guide.read_text().split('\nfloat32 and GPUs\n')[1]
    sentence = section.split('except for')[1].split('\n\n')[0]
    listed = set(re.findall(r':py:func:`~?(pvlib\.[\w.]+)`', sentence))
    assert listed == {qualified_name(k) for k, entry in SUPPORTED.items()
                      if entry.float32 is not True}


# --- what a function that declines loses ------------------------------------

DIODE = (7., 1e-9, 0.3, 1.5)  # without the shunt resistance


@pytest.mark.parametrize('resistance_shunt, low, high', [
    (300., 0., 1e-4), (1e4, 1e-5, 1e-2), (1e6, 1e-3, 1.)])
def test_v_from_i_float32_loses_digits_as_shunt_resistance_grows(
        resistance_shunt, low, high):
    # V = (IL + I0 - I) Rsh - I Rs - a W, where the first and last terms
    # are nearly equal and grow with Rsh. The bounds are wide, since the
    # error depends on how the platform rounds exp and log. If this fails
    # because v_from_i got better, promise float32 in its entry
    photocurrent, saturation_current, resistance_series, nNsVth = DIODE
    args = (0., photocurrent, saturation_current, resistance_series,
            resistance_shunt, nNsVth)
    expected = pvsystem.v_from_i(*(np.array([x]) for x in args))
    out = pvsystem.v_from_i(*(np.array([x], dtype=np.float32) for x in args))
    error = abs(out[0] - expected[0]) / expected[0]
    assert low <= error < high


def test_i_from_v_float32_keeps_its_digits_for_any_shunt_resistance():
    photocurrent, saturation_current, resistance_series, nNsVth = DIODE
    for resistance_shunt in (300., 1e4, 1e6, np.inf):
        args = (25., photocurrent, saturation_current, resistance_series,
                resistance_shunt, nNsVth)
        expected = pvsystem.i_from_v(*(np.array([x]) for x in args))
        out = pvsystem.i_from_v(
            *(np.array([x], dtype=np.float32) for x in args))
        assert_allclose(out, expected, rtol=RTOL)


# --- no float64 -------------------------------------------------------------

def test_has_float64():
    assert _xa.has_float64(np)
    torch = _torch()
    xp = _xa.array_namespace(torch.ones(1))
    assert _xa.has_float64(xp, torch.device('cpu'))


def test_jax_without_x64_has_no_float64():
    jnp = _jax()
    import jax
    jax.config.update('jax_enable_x64', False)
    zenith = jnp.asarray([20., 40., 60., 80.])
    assert zenith.dtype == jnp.float32
    assert not _xa.has_float64(_xa.array_namespace(zenith))
    # other functions work in float32, also from integers
    assert iam.ashrae(zenith).dtype == jnp.float32
    assert iam.ashrae(jnp.asarray([20, 40])).dtype == jnp.float32
    # day of year from datetimes
    out = irradiance.get_extra_radiation(
        INDEX, solar_constant=jnp.asarray([1361.] * 4))
    assert out.dtype == jnp.float32
    assert_allclose(out, irradiance.get_extra_radiation(
        INDEX, solar_constant=1361.), rtol=RTOL)


@pytest.mark.parametrize('times', ['datetimes', 'integers', 'float32'])
def test_jax_without_x64_solar_position_raises(times):
    # never a float32 time, which would be minutes off
    jnp = _jax()
    import jax
    jax.config.update('jax_enable_x64', False)
    latitude = jnp.asarray([32.2] * 4)
    unix = tools.datetime_to_unix(INDEX)
    time = {'datetimes': INDEX,
            'integers': jnp.asarray(np.asarray(unix, dtype=np.int32)),
            'float32': jnp.asarray(unix)}[times]
    with pytest.raises(TypeError, match='jax_enable_x64'):
        solarposition.spa_python(time, latitude, -110.9)


# --- Apple's GPU ------------------------------------------------------------

@pytest.fixture
def mps():
    torch = _torch()
    if not torch.backends.mps.is_available():
        pytest.skip("needs Apple's GPU")
    return torch.device('mps')


@pytest.mark.parametrize('case', FLOAT32)
def test_mps_matches_float64(case, mps):
    torch = _torch()
    _skip_unpromised(case)
    entry = SUPPORTED[case]
    out = function(case)(
        **{k: torch.tensor(v, dtype=torch.float32, device=mps)
           for k, v in entry.arrays.items()}, **entry.params)
    assert all(o.device.type == 'mps' for o in _outputs(out).values())
    _assert_close_to_float64(case, out, lambda x: x.cpu().numpy())


@pytest.mark.parametrize('case', [
    case for case in SUPPORTED if unix_parameters(case)])
def test_mps_functions_of_unix_seconds_raise(case, mps):
    torch = _torch()
    entry = SUPPORTED[case]
    inputs = {k: torch.tensor(np.asarray(v, dtype=np.int64), device=mps)
              if k in unix_parameters(case)
              else torch.tensor(v, dtype=torch.float32, device=mps)
              for k, v in entry.arrays.items()}
    with pytest.raises(TypeError, match='on the CPU'):
        function(case)(**inputs, **entry.params)


def test_mps_datetimes(mps):
    torch = _torch()
    latitude = torch.tensor([32.2] * 4, device=mps)
    with pytest.raises(TypeError, match='on the CPU'):
        solarposition.spa_python(INDEX, latitude, -110.9)
    # the day of year needs no float64
    out = irradiance.get_extra_radiation(
        INDEX, solar_constant=torch.tensor([1361.] * 4, device=mps))
    assert out.device.type == 'mps'
    assert_allclose(out.cpu().numpy(), irradiance.get_extra_radiation(
        INDEX, solar_constant=1361.), rtol=RTOL)


def test_mps_integers_become_float32(mps):
    torch = _torch()
    out = iam.ashrae(torch.tensor([10, 20, 30], device=mps))
    assert out.dtype == torch.float32 and out.device.type == 'mps'
    assert not _xa.has_float64(_xa.array_namespace(out), mps)


def test_mps_solar_position_from_the_cpu(mps):
    # what the errors advise: float64 on the CPU, then move the angles
    torch = _torch()
    position = solarposition.spa_python(INDEX, 32.2, -110.9)
    zenith = torch.tensor(position['apparent_zenith'].to_numpy(),
                          dtype=torch.float32, device=mps)
    azimuth = torch.tensor(position['azimuth'].to_numpy(),
                           dtype=torch.float32, device=mps)
    out = irradiance.aoi(torch.tensor(30., device=mps), 180., zenith,
                         azimuth)
    assert out.device.type == 'mps'
    assert_allclose(out.cpu().numpy(), irradiance.aoi(
        30., 180., position['apparent_zenith'], position['azimuth']),
        rtol=RTOL)
