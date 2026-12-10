# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Include the repository model catalog in the installed package."""

from setuptools import find_namespace_packages
from setuptools import setup

catalog_package = "cortex_training._catalog_data"
setup(
    packages=[*find_namespace_packages(where="src", include=["cortex_training*"]), catalog_package],
    package_dir={"": "src", catalog_package: "model-catalog/models"},
)
