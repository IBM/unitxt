import glob
import os
import time
import traceback
import tracemalloc
import urllib.error

import psutil
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout
from unitxt.loaders import MissingKaggleCredentialsError
from unitxt.logging_utils import get_logger
from unitxt.settings_utils import get_constants, get_settings
from unitxt.text_utils import print_dict
from unitxt.utils import import_module_from_file

from tests.utils import CatalogPreparationTestCase

logger = get_logger()
constants = get_constants()
setting = get_settings()

# Upstream HTTP statuses that indicate a transient dataset-host problem rather
# than a regression in this repository: too many requests, and the 5xx family.
IGNORED_HTTP_STATUSES = frozenset({429, *range(500, 600)})

# The Hub marks this repository disabled and denies downloads. Keep generating
# its catalog entries, but skip live-data validation until it is available again.
# https://huggingface.co/datasets/0x22almostEvil/multilingual-wikihow-qa-16k
UNAVAILABLE_DATASET_PREPARATIONS = {
    "cards/almost_evil_ml_qa.py": "WikiHow QA dataset is disabled on Hugging Face",
    "cards/almost_evil_ml_qa_mulitlingual.py": "WikiHow QA dataset is disabled on Hugging Face",
}

project_dir = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
glob_query = os.path.join(project_dir, "prepare", "**", "*.py")
all_preparation_files = glob.glob(glob_query, recursive=True)
# Make sure the order in which the tests are run is deterministic
# Having a different order for local testing and github testing may cause diffs in results.
all_preparation_files.sort()
num_par = 1  # num of parallel executions
logger.critical(
    f"Over all, {len(all_preparation_files)} files will now be tested over {num_par} parallel processes."
)
# the following should be any of modulo num_par: 0,1,2,3,4,5,6,7,8,.. num_par-1
modulo = 0
all_preparation_files = [
    file for i, file in enumerate(all_preparation_files) if i % num_par == modulo
]


class TestCatalogPreparation(CatalogPreparationTestCase):
    def test_preparations(self):
        logger.info(glob_query)
        all_preparation_files_as_string = "\n".join(
            [file.split("prepare")[-1][1:] for file in all_preparation_files]
        )
        logger.critical(
            f"Testing {len(all_preparation_files)} preparation files: \n{all_preparation_files_as_string}\n"
        )
        stats = {}
        for file in all_preparation_files:
            passed = True
            error = None
            logger.critical(
                "\n_____________________________________________\n"
                f"  Testing preparation file:\n  {file}."
                "\n_____________________________________________\n"
            )
            process = psutil.Process()
            start_memory = process.memory_info().rss / (1024**3)  # Convert bytes to GB
            disk_start = psutil.disk_io_counters()
            start_time = time.time()
            tracemalloc.start()

            with self.subTest(file=file):
                relative_file = os.path.relpath(
                    file, os.path.join(project_dir, "prepare")
                ).replace(os.sep, "/")
                if relative_file in UNAVAILABLE_DATASET_PREPARATIONS:
                    # Still exercise catalog generation, including serialization
                    # errors, and make the missing live-data coverage explicit.
                    with setting.context(test_card_disable=True):
                        import_module_from_file(file)
                    self.skipTest(UNAVAILABLE_DATASET_PREPARATIONS[relative_file])
                try:
                    import_module_from_file(file)
                except Exception as e:
                    error = e
                    passed = False
                    current_exception = e
                    while current_exception:
                        if isinstance(current_exception, (GatedRepoError)):
                            passed = False
                            break
                        if isinstance(
                            current_exception,
                            (
                                ReadTimeout,
                                RequestsConnectionError,
                                HfHubHTTPError,
                                MissingKaggleCredentialsError,
                                urllib.error.URLError,
                            ),
                        ):
                            # Transient upstream problems (rate limiting, outages)
                            # are not regressions in this repo, so they must not
                            # fail the build. A hard client error such as 404 or
                            # 410 still fails, so a dataset that has really gone
                            # away is not silently ignored.
                            if (
                                isinstance(current_exception, urllib.error.HTTPError)
                                and current_exception.code not in IGNORED_HTTP_STATUSES
                            ):
                                break
                            passed = True
                            break
                        current_exception = (
                            current_exception.__cause__ or current_exception.__context__
                        )

                if passed:
                    if error is None:
                        logger.info(f"Testing preparation file: {file} passed")
                    else:
                        logger.critical(
                            f"Testing preparation file: {file} failed with ignored error: {error}\n{traceback.format_exc()}"
                        )
                else:
                    raise error

                self.assertTrue(passed)

            elapsed_time = time.time() - start_time
            disk_end = psutil.disk_io_counters()
            read_gb = (disk_end.read_bytes - disk_start.read_bytes) / (1024**3)
            write_gb = (disk_end.write_bytes - disk_start.write_bytes) / (1024**3)

            tracemalloc.stop()
            _, peak = tracemalloc.get_traced_memory()
            # Convert to GB
            peak_memory_python = peak / (1024**3)  # Convert bytes to GB
            peak_memory_system = (
                process.memory_info().rss / (1024**3) - start_memory
            )  # Convert bytes to GB

            minutes = int(elapsed_time // 60)
            seconds = int(elapsed_time % 60)
            formatted_time = f"{minutes:02}:{seconds:02}"
            logger.info(
                "\n_____________________________________________\n"
                f"  Finished testing preparation file:\n  {file}."
                f"  Elapsed Time: {formatted_time}\n"
                f"  Peak Python Memory Usage: {peak_memory_python:.4f} GB\n"
                f"  Peak System RAM Usage: {peak_memory_system:.4f} GB\n"
                f"  Disk Write: {write_gb:.4f} GB, Disk Read: {read_gb:.4f} GB"
                "\n_____________________________________________\n"
            )

            stats[
                file.split("prepare")[-1][1:]
            ] = f"Time: {formatted_time}, RAM: {peak_memory_system:.2f} GB, Disk: {write_gb:.2f} GB"

        logger.critical(f"Preparation times table for {len(stats)} files:")
        times = dict(sorted(stats.items(), key=lambda item: item[1], reverse=True))
        print_dict(times, log_level="critical")
