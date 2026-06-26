from __future__ import annotations

import os
from decimal import Decimal
from typing import Protocol

from polymarket import AsyncPublicClient, AsyncSecureClient, OrderSide

from btc_polymarket_bot.core.config import PolymarketConfig


class PolymarketTradingClient(Protocol):
    async def get_collateral_balance_usdc(self) -> float:
        ...

    async def place_limit_order(
        self,
        *,
        token_id: str,
        price: float,
        size: float,
        side: OrderSide,
        post_only: bool,
        builder_code: str | None,
    ) -> str:
        ...

    async def cancel_order(self, order_id: str) -> None:
        ...

    async def order_open_size(self, order_id: str) -> float:
        ...


class UnifiedPolymarketClient:
    """Thin execution wrapper around the official unified Polymarket SDK."""

    def __init__(self, secure_client: AsyncSecureClient, public_client: AsyncPublicClient | None = None) -> None:
        self.secure_client = secure_client
        self.public_client = public_client

    @classmethod
    async def create_from_env(cls, config: PolymarketConfig) -> UnifiedPolymarketClient:
        private_key = os.getenv(config.private_key_env)
        if not private_key:
            raise RuntimeError(f"missing private key environment variable {config.private_key_env}")
        wallet = os.getenv(config.wallet_env) if config.wallet_env else None
        secure = await AsyncSecureClient.create(private_key=private_key, wallet=wallet)
        return cls(secure_client=secure)

    async def close(self) -> None:
        await self.secure_client.close()
        if self.public_client is not None:
            await self.public_client.close()

    async def get_collateral_balance_usdc(self) -> float:
        balance = await self.secure_client.get_balance_allowance(asset_type="COLLATERAL")
        return balance.balance / 1_000_000.0

    async def place_limit_order(
        self,
        *,
        token_id: str,
        price: float,
        size: float,
        side: OrderSide,
        post_only: bool,
        builder_code: str | None,
    ) -> str:
        response = await self.secure_client.place_limit_order(
            token_id=token_id,
            price=Decimal(str(price)),
            size=Decimal(str(size)),
            side=side,
            post_only=post_only,
            builder_code=builder_code,
        )
        if not response.ok:
            raise RuntimeError(f"order rejected: {response.code} {response.message}")
        return response.order_id

    async def cancel_order(self, order_id: str) -> None:
        await self.secure_client.cancel_order(order_id=order_id)

    async def order_open_size(self, order_id: str) -> float:
        order = await self.secure_client.get_order(order_id=order_id)
        return max(0.0, float(order.original_size - order.size_matched))
