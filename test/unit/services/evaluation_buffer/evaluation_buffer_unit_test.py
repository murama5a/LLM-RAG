from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from src.services.evaluation_buffer.service import EvaluationBufferService


def test_put_and_get():
    service = EvaluationBufferService()

    key = "key_1"
    value = "value_1"

    service.put(key=key, value=value)

    assert service.get(key=key) == value
    assert service.get(key=value) is None


def test_overwrite_existing_value_by_key():
    service = EvaluationBufferService()

    key = "key_1"

    old_value = "value_1"
    new_value = "value_2"

    service.put(key=key, value=old_value)
    service.put(key=key, value=new_value)

    assert service.get(key=key) == new_value


def test_delete():
    service = EvaluationBufferService()

    key = "key_1"
    value = "value_1"

    service.put(key=key, value=value)
    service.delete(key=key)

    assert service.get(key=key) is None

    service.delete(key=value)


def test_clear():
    service = EvaluationBufferService()

    key_1 = "key_1"
    key_2 = "key_2"

    service.put(key=key_1, value="value_1")
    service.put(key=key_2, value="value_2")

    service.clear()

    assert service.get(key=key_1) is None
    assert service.get(key=key_2) is None


def test_ttl_expiration():
    current_time = 0.0
    key = "key"
    value = "value"

    service = EvaluationBufferService(
        maxsize=2,
        ttl=20,
        timer=lambda: current_time,
    )

    service.put(key=key, value=value)
    assert service.get(key=key) == value

    current_time += 15.0
    assert service.get(key=key) == value

    current_time += 6.0
    assert service.get(key=key) is None


def test_max_size_replacement():
    service = EvaluationBufferService(maxsize=2)

    key_1 = "key_1"
    value_1 = "value_1"

    key_2 = "key_2"
    value_2 = "value_2"

    key_3 = "key_3"
    value_3 = "value_3"

    service.put(key=key_1, value=value_1)
    service.put(key=key_2, value=value_2)
    service.put(key=key_3, value=value_3)

    assert service.get(key=key_1) is None
    assert service.get(key=key_2) == value_2
    assert service.get(key=key_3) == value_3


def test_concurrent_read_write_delete_stress():
    service = EvaluationBufferService(maxsize=50, ttl=60)

    num_threads = 20
    iterations = 200
    barrier = Barrier(num_threads)

    def worker(thread_id: int):
        barrier.wait()
        for i in range(iterations):
            key = f"key_{i % 30}"
            service.put(key, f"val_{thread_id}_{i}")
            _ = service.get(key)
            if i % 5 == 0:
                service.delete(key)

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(worker, tid) for tid in range(num_threads)]

        for future in futures:
            future.result(timeout=5.0)
