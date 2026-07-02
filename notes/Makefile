# Build TPS-OPES benchmark notes PDF
# Prefer tectonic (bundled via pixi); fall back to pdflatex if installed.
MAIN = tps_opes_benchmark_suite
LATEX ?= $(shell command -v tectonic 2>/dev/null || command -v pdflatex 2>/dev/null)

.PHONY: all clean

all: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex
ifeq ($(notdir $(LATEX)),tectonic)
	tectonic -X compile $(MAIN).tex
else ifneq ($(LATEX),)
	pdflatex -interaction=nonstopmode $(MAIN).tex
	pdflatex -interaction=nonstopmode $(MAIN).tex
else
	$(error No LaTeX compiler found. Install tectonic: pixi global install tectonic)
endif

clean:
	rm -f $(MAIN).pdf $(MAIN).aux $(MAIN).log $(MAIN).out $(MAIN).toc
	rm -rf _minted-$(MAIN)
