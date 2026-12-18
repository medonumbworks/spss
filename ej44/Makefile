CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall -Wextra
LDLIBS  = -lm

all: evaluator anneal

evaluator: evaluator.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

anneal: anneal.c
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f evaluator anneal

.PHONY: all clean
