from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import settings


def _make_engine(url: str) -> AsyncEngine:
    kwargs: dict[str, object] = {"echo": False}
    if url.startswith("postgresql"):
        kwargs.update({"pool_size": 10, "max_overflow": 20, "pool_pre_ping": True})
    return create_async_engine(url, **kwargs)


engine: AsyncEngine = _make_engine(settings.DATABASE_URL)
AsyncSessionLocal = async_sessionmaker(
    bind=engine, class_=AsyncSession, expire_on_commit=False, autoflush=False
)


async def get_db() -> AsyncIterator[AsyncSession]:
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
