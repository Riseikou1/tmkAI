.PHONY: api

api:
	@PYTHONPATH=apps/api:packages/core uv run --locked uvicorn tmk_api.main:create_app --factory --host 127.0.0.1 --port 8000
