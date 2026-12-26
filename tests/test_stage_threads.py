import cv2
import pytest
import SimpleITK as sitk

from valis import registration, valtils


def test_limit_stage_threads_sets_and_restores(monkeypatch):
    monkeypatch.delenv(registration.STAGE_THREADS_ENV, raising=False)
    n_cpu = valtils.get_ncpus_available()
    if n_cpu < 2:
        pytest.skip("needs at least 2 CPUs")
    before = (cv2.getNumThreads(), sitk.ProcessObject.GetGlobalDefaultNumberOfThreads())

    with registration._limit_stage_threads(1) as n:
        assert n == 1
        assert valtils.get_ncpus_available() == 1
        assert cv2.getNumThreads() == 1
        assert sitk.ProcessObject.GetGlobalDefaultNumberOfThreads() == 1

    assert valtils.get_ncpus_available() == n_cpu
    assert (cv2.getNumThreads(), sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()) == before


def test_limit_stage_threads_restores_on_error():
    n_cpu = valtils.get_ncpus_available()
    with pytest.raises(RuntimeError):
        with registration._limit_stage_threads(1):
            raise RuntimeError
    assert valtils.get_ncpus_available() == n_cpu


def test_stage_thread_count(monkeypatch):
    monkeypatch.delenv(registration.STAGE_THREADS_ENV, raising=False)
    assert registration._stage_thread_count() == max(1, valtils.get_ncpus_available() // 4)
    monkeypatch.setenv(registration.STAGE_THREADS_ENV, "3")
    assert registration._stage_thread_count() == 3
    monkeypatch.setenv(registration.STAGE_THREADS_ENV, "0")
    assert registration._stage_thread_count() is None
    with registration._limit_stage_threads() as n:
        assert n is None
