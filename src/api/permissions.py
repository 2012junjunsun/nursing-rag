"""步骤 15：服务端固定角色解析。

安全前提：步骤 8 的 `role_allowed()` 在 `role` 为空时会**全部放行**。
因此本模块保证返回的角色永远非空且合法，任何异常直接抛错，
绝不静默降级成「无角色」。

角色来源优先级：

1. `config/.env` 的 `CURRENT_ROLE`（用户可覆盖，不进版本库）
2. `config/config.yaml` 的 `permissions.default_role`（默认值，进版本库）

前端不再提交角色；API 一律使用服务端解析出的角色。
"""

from src.config_loader import load_config, load_secret

DEFAULT_ALLOWED_ROLES = ("护理部主任", "护理部干事", "护士长", "临床护士")


def _permission_cfg(config: dict | None = None) -> dict:
    cfg = config if config is not None else load_config()
    return cfg.get("permissions", {}) or {}


def allowed_roles(config: dict | None = None) -> tuple[str, ...]:
    pcfg = _permission_cfg(config)
    return tuple(pcfg.get("allowed_roles") or DEFAULT_ALLOWED_ROLES)


def validate_role(role: str, config: dict | None = None) -> str:
    """校验角色非空且在允许集合内；不合法直接抛错。"""
    permitted = allowed_roles(config)
    if not isinstance(role, str) or not role.strip() or role.strip() not in permitted:
        raise ValueError(
            f"服务端角色 {role!r} 不在允许集合 {permitted}；"
            "请修正 config/.env 的 CURRENT_ROLE 或 config.yaml 的 "
            "permissions.default_role，禁止以空角色绕过权限过滤"
        )
    return role.strip()


def resolve_role(config: dict | None = None) -> tuple[str, str]:
    """返回 `(角色, 来源)`；来源为 `env` 或 `config_default`。"""
    pcfg = _permission_cfg(config)
    raw = load_secret("CURRENT_ROLE")
    if raw and raw.strip():
        return validate_role(raw, config), "env"
    default = str(pcfg.get("default_role", "护理部主任")).strip()
    return validate_role(default, config), "config_default"
