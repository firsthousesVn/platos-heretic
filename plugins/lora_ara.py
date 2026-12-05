# SPDX-License-Identifier: AGPL-3.0-or-later
"""Stock (upstream) ARA: LoRA-adapter path, no activation hooks (plugin; core Heretic untouched).

In this fork every hook-capable modifier is routed through HookRuntime. Declaring
supports_hooks = False sends ARA down its original LoRA code path. Settings: [modifier.LoRAARA].
"""

from heretic.modifiers.ara import ARA


class LoRAARA(ARA):
    supports_hooks = False
