# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from unsloth_zoo.tokenizers_from_transformers_5 import patch_named_tokenizers_from_transformers_5, patch_tokenizers_backend_class

from .common import TEMPORARY_PATCHES

TEMPORARY_PATCHES.append(patch_tokenizers_backend_class)
TEMPORARY_PATCHES.append(patch_named_tokenizers_from_transformers_5)
