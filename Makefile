# Conda setup for robo_tsa. Run `make help` for targets.
ENV_NAME ?= robo-tsa
RUN      := conda run --no-capture-output -n $(ENV_NAME)

.DEFAULT_GOAL := help
.PHONY: help env update check dotenv remove

help:
	@echo "make env     - create the '$(ENV_NAME)' conda env and install everything (incl. chromadb)"
	@echo "make update  - re-install after pyproject.toml changes"
	@echo "make check   - import-test the key packages and ground the ASP knowledge base"
	@echo "make remove  - delete the '$(ENV_NAME)' conda env"
	@echo "then: conda activate $(ENV_NAME)"

env: dotenv
	@if conda env list | grep -qE '^$(ENV_NAME)[[:space:]]'; then \
		echo "env '$(ENV_NAME)' exists - updating"; \
		conda env update -n $(ENV_NAME) -f environment.yml --prune; \
	else \
		conda env create -n $(ENV_NAME) -f environment.yml; \
	fi
	@$(MAKE) --no-print-directory check

update:
	conda env update -n $(ENV_NAME) -f environment.yml --prune

check:
	@$(RUN) python -c "import chromadb, clingo, langchain, openai, pint, pydantic, robo_tsa; \
print('chromadb', chromadb.__version__, '| clingo', clingo.__version__)"
	@$(RUN) python -c "import clingo; c = clingo.Control(['0', '--warn=none']); \
c.load('input/golden_rules/asp/encoding.lp'); c.load('input/golden_rules/asp/rules.lp'); c.ground([('base', [])]); \
print('ASP knowledge base grounds OK')"

# .env must exist even for scripts that never call an LLM
dotenv:
	@test -f .env || (cp .env.template .env && echo "created .env from .env.template")

remove:
	conda env remove -y -n $(ENV_NAME)
