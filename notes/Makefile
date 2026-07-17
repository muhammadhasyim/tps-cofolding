# Build TPS-OPES benchmark notes PDF
# Prefer tectonic (bundled via pixi); fall back to pdflatex if installed.
MAIN ?= tps_opes_benchmark_suite
NOTES = $(MAIN).pdf score_tempering_reweighting.pdf
LATEX ?= $(shell command -v tectonic 2>/dev/null || command -v pdflatex 2>/dev/null)

.PHONY: all clean score-tempering-notes

all: $(NOTES)

score-tempering_reweighting.pdf: score_tempering_reweighting.tex
ifeq ($(notdir $(LATEX)),tectonic)
	tectonic -X compile score_tempering_reweighting.tex
else ifneq ($(LATEX),)
	pdflatex -interaction=nonstopmode score_tempering_reweighting.tex
else
	$(error No LaTeX compiler found. Install tectonic: pixi global install tectonic)
endif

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
	rm -f $(NOTES) $(MAIN).aux $(MAIN).log $(MAIN).out $(MAIN).toc
	rm -f score_tempering_reweighting.aux score_tempering_reweighting.log
	rm -rf _minted-$(MAIN)
