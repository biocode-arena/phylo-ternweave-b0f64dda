# TernWeave 0.1.0

## Algorithm

TernWeave infers a single unrooted, bifurcating topology for an aligned DNA or protein FASTA. Its main objective is approximate maximum likelihood. It uses distances to start the search and to suggest placements, and a separate local voting step when multiple loci are present.

### Starting tree

A two-bit encoding with validity masks for DNA and byte comparisons for proteins count differences at mutually observed sites. Each partition gets a multiple-hit correction of the form

    d = s a ((1 - p/s)^(-1/a) - 1)

Here p is the smoothed mismatch fraction, s is the mismatch probability for independent draws from the estimated background, and a is 0.85 for DNA or 1.25 for protein. The correction has a saturation floor and distance cap. For composition outliers a normalized match correlation adjusts p. The outlier estimate compares residue counts to the total expected frequencies across the columns that taxon covers, with shrinkage for sampling noise.

Distances are pooled by overlap. In incomplete supermatrices a sample of pairs estimates relative locus rates to adjust for which loci overlap. Pairs without overlap use a short path through a nearby taxon when available. The starting tree uses variance-weighted neighbor joining. A lower bound on the join criterion in each row is updated using the greatest change in the column offsets. A row that cannot beat the current best pair needs no scan.

### Evolution model

Edge-disjoint tip pairs from the initial tree supply substitution counts grouped by divergence. The program fits a reversible rate matrix by iterative observed-to-predicted mismatch ratios with regularization. The expected counts use distances fitted separately to each band and a gamma rate correction. Proteins use a prior interpolating between equal exchangeabilities and rounded LG exchangeabilities based on their agreement with the alignment. State frequencies come from the alignment. A symmetric eigendecomposition gives transition probabilities and derivatives.

Pruning on the starting tree at 17 log-spaced rates gives a likelihood curve for each site. An iterative mixture fit pools information across columns. Subsequent search uses posterior mean rates sorted and grouped into blocks for vectorization. For composition outliers, uncertain terminal likelihoods discount excess occurrences of enriched states, with less discount at conserved sites. This is a heuristic correction for convergence.

### Tree search

Directional conditional likelihoods are cached at internal nodes. On a branch, products of projections onto the rate matrix eigenvectors allow repeated derivative evaluations without repeating the pruning recursion. A bracketed Newton iteration fits branch lengths. Independent clades and alternative tree moves are distributed over OpenMP workers.

The first rounds of nearest-neighbor interchange (NNI) screen edges using the loss from contracting the central branch and use short local fits. A later pass optimizes all five branches around competitive resolutions. High-gain moves with nonoverlapping centers can be accepted together. The search revisits neighborhoods of changes and periodically refreshes the whole tree.

Subtree pruning and regrafting (SPR) compares the conditional likelihood of inserting the detached component at different edges. Only messages along the affected path have to change. The search prunes low-scoring directions, shortlists edges by a midpoint approximation and optimizes the three branches at a proposed insertion. For divergent terminals, distance neighbors can also nominate a distant location. The program recomputes messages with the query removed before accepting a move.

### Multilocus evidence

Each locus gets an independent branch fit on the shared topology using that locus's columns. Around an internal edge, relative likelihoods for the three local resolutions are softened and normalized to sum to one. A strongly supported locus therefore supplies at most one vote, even if it is very long. If a whole incident component has no observed characters at that locus, it abstains. The algorithm combines votes across loci, requires a winning margin and revisits changed neighborhoods for up to four rounds. Only one backbone tree is written.

## Workflow

Run the following from the directory containing `treebuild`.

```sh
bash treebuild/build.sh
bash treebuild/run.sh msa.fasta out.nwk 8
```

1. `build.sh` compiles `main.cpp` and the local headers with g++ in C++17 mode, OpenMP and native CPU optimization. `run.sh` accepts the input path, output path and thread count. It builds if the executable is absent and sets the OpenMP environment.
2. `main.cpp` coordinates the stages. `base.hpp` reads FASTA and any sibling `loci.tsv`, retaining the locus name and converting one-based inclusive coordinates to half-open intervals. It also implements the unrooted adjacency structure and Newick output.
3. `join.hpp` computes distances, records candidate terminal neighbors and constructs the starting tree.
4. `infer.hpp` coordinates likelihood refinement. `model.hpp` estimates the substitution model. `likelihood.hpp` estimates site rates and implements conditional likelihoods, transition tables, branch derivatives and branch optimization.
5. `search.hpp` performs directional passes, NNI evaluation and compatible move selection. `regraft.hpp` tests subtree moves. `loci.hpp` combines local evidence across partitions.
6. The result goes to the requested Newick file as a topology with a three-way display root for three or more leaves. Internal branch estimates are used during inference only. Diagnostics go to standard error. `tool.json` declares the CPU DNA and protein profiles.

## References

- [Gascuel (1997), BIONJ](https://doi.org/10.1093/oxfordjournals.molbev.a025808) for the variance-weighted reduction.
- [Felsenstein (1981), Evolutionary trees from DNA sequences](https://doi.org/10.1007/BF01734359) for likelihood pruning.
- [Le and Gascuel (2008), An improved general amino acid replacement matrix](https://doi.org/10.1093/molbev/msn067) for LG. The numeric prior uses the published exchangeabilities rounded from [this tabulation](https://bioinformatics.stackexchange.com/questions/14508/amino-acids-substitution-probability). No external program or substitution library is needed.
- [Effects of nucleotide composition bias on the success of the parsimony criterion in phylogenetic inference](https://pubmed.ncbi.nlm.nih.gov/11371591/) and [Inferring the Deep Past from Molecular Data](https://academic.oup.com/gbe/article/13/5/evab067/6192802) for background on compositional convergence.

## Development results

The sole development set was `../dev/mini` (60 taxa, 800 aligned DNA sites, 57 nontrivial unrooted reference splits). I used a local split check because the supplied scorer file delegates to the harness. The check orients each split away from one fixed leaf, ignores branch lengths, deduplicates equivalent splits, compares exact case-sensitive leaf multiplicities and requires a single semicolon-terminated tree. It is specific to the simple labels on this development set.

### Final measurements

Times are wall seconds around the entire shell invocation, excluding compilation and scoring. Each of the 22 runs produced the expected leaf multiset, 57 output splits and 53 shared splits (92.98% recall). The final output files were byte-identical.

| Requested threads | Runs | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|
| 8 | 11 | 0.05025 | 0.05948 | 0.09901 |
| 1 | 11 | 0.05406 | 0.05537 | 0.05797 |

This example is small enough that startup and scheduling influence the results. There was no median speedup with eight requested threads in the final series. The worker count is bounded by the argument and by the available work. For example, this input uses up to two workers in the final likelihood search.

The following commands recreate my local timing and split checks from the parent of the tool directory. The helper and all outputs stay outside the submission.

```sh
cat > measure.py <<'PY'
import statistics, subprocess, time, sys
from collections import Counter
import re

msa = '../dev/mini/msa.fasta'
labels = [s[1:].strip() for s in open(msa) if s.startswith('>')]
def splits(path):
    text = re.sub(r':[^,();]*', '', open(path).read())
    words = iter(re.findall(r'[(),;]|[^,();:\s]+', text))
    edges = set()
    def parse():
        x = next(words)
        if x == '(':
            leaves = parse()
            while (t := next(words)) == ',':
                leaves += parse()
            assert t == ')'
        else:
            leaves = [x]
        side = set(leaves)
        if labels[0] in side:
            side = set(labels) - side
        if min(len(side), len(labels) - len(side)) > 1:
            edges.add(frozenset(side))
        return leaves
    assert Counter(parse()) == Counter(labels)
    assert list(words) == [';']
    return edges

truth = splits('../dev/mini/true.nwk')
out, threads, repeats = sys.argv[1:]
times = []
for i in range(int(repeats)):
    start = time.perf_counter()
    subprocess.run(['bash','treebuild/run.sh',msa,out,threads], check=True)
    times.append(time.perf_counter()-start)
    tree = splits(out)
    print(len(tree), len(tree & truth), len(truth), times[-1])
print('min median max', min(times), statistics.median(times), max(times))
PY
bash treebuild/build.sh
python3 measure.py final8.nwk 8 11 2>final8.log
python3 measure.py final1.nwk 1 11 2>final1.log
cmp final1.nwk final8.nwk
```

### Development tradeoffs

The following are historical measurements from earlier source revisions on the same mini alignment. Wall times varied across series. Each revision was built with `bash treebuild/build.sh`. The local `check.py` helper below uses the same split definition and times the same subprocess as the final check, checking the last tree of each series.

| Revision | Command | Shared splits | Median seconds |
|---|---|---:|---:|
| Distance tree alone | `python3 check.py base.nwk 8 5` | 39 | 0.04043 |
| Likelihood NNI | `python3 check.py ml.nwk 8 3` | 53 | 0.08040 |
| Packed comparisons and NNI | `python3 check.py packed.nwk 8 5` | 53 | 0.07173 |
| Also local SPR | `python3 check.py spr.nwk 8 3` | 53 | 0.08775 |
| Faster local updates and short initial branch fit | `python3 check.py quick.nwk 8 5` | 52 | 0.03124 |
| Restored extra initial branch fit | `python3 check.py extra.nwk 8 5` | 53 | 0.03949 |

The extra fit gained one split in this comparison. In an experimental build, an additional rate fit after the search changed 53 shared splits to 52. I kept one rate estimation stage. The historical commands were `bash variants/build.sh`, `OMP_WAIT_POLICY=PASSIVE ./variants/ternweave ../dev/mini/msa.fasta finalvar.nwk 8 2>vary.log`, `python3 check.py seed2.nwk` and `python3 check.py refit2.nwk`. This variant was a development-only driver. The composition correction detected zero outliers on this input. I also compared requested thread counts in alternating order before the last worker threshold change. The medians for 1, 2, 4 and 8 requested threads across eight runs each were 0.06823, 0.05800, 0.07084 and 0.07025 seconds. This motivated using fewer workers on small inputs.

```sh
cat > check.py <<'PY'
import sys, re, subprocess, time, statistics
from collections import Counter
names=[l[1:].strip() for l in open('../dev/mini/msa.fasta') if l[0]=='>']
def read(path):
    tokens=iter(re.findall(r"[(),;]|[^,();:\s]+",re.sub(r":[^,();]*","",open(path).read())))
    splits=set()
    def parse():
        a=next(tokens)
        if a=="(":
            s=parse()
            while (b:=next(tokens))==",":s+=parse()
            assert b==')'
        else:s=[a]
        left,right=set(s),set(names)-set(s)
        if min(len(left),len(right))>1:
            splits.add(frozenset(left if names[0] in right else right))
        return s
    assert Counter(parse())==Counter(names)
    assert list(tokens)==[';']
    return splits
truth=read('../dev/mini/true.nwk')
if len(sys.argv)>2:
    times=[]
    for i in range(int(sys.argv[3])):
        t=time.perf_counter()
        subprocess.run(['bash','treebuild/run.sh','../dev/mini/msa.fasta',sys.argv[1],sys.argv[2]],check=True)
        times.append(time.perf_counter()-t)
    print('median seconds',round(statistics.median(times),6),times)
s=read(sys.argv[1])
print(len(s),len(s&truth),'/',len(truth),len(s&truth)/len(truth))
for a in sorted(truth-s,key=lambda x:(len(x),min(x))):
    print('miss',','.join(sorted(x.lstrip('T0') for x in (a if len(a)<=30 else set(names)-a))))
PY
cat > threads.py <<'PY'
import subprocess,time,statistics
a={n:[] for n in [1,2,4,8]}
for r in range(8):
    for n in (list(a) if r%2 else list(reversed(a))):
        t=time.perf_counter()
        subprocess.run(['bash','treebuild/run.sh','../dev/mini/msa.fasta','threads.nwk',str(n)],check=True,stderr=subprocess.DEVNULL)
        a[n].append(time.perf_counter()-t)
        assert open('threads.nwk').read()==open('final8.nwk').read()
for n in a:print(n,min(a[n]),statistics.median(a[n]),max(a[n]))
PY
python3 threads.py
```

A separate diagnostic build forced the parallel traversal and masked comparison paths on the same development data. With the original starting tree it recovered 53 splits. After swapping seven pairs of leaves on the starting tree it recovered 50 splits with and without distant candidates. One and eight requested threads produced identical files within each condition. This was a stress test of search behavior, with no alignment changes. The commands below describe the diagnostic copy made before the last worker threshold adjustment.

```sh
mkdir -p stress
cp treebuild/*.hpp treebuild/main.cpp treebuild/build.sh stress/
sed -i 's/kSize()\/360000/kSize()\/20000/' stress/search.hpp
sed -i 's/bool complete=true;/bool complete=false;/' stress/join.hpp
sed -i '/Tree t=join/a\        if(getenv("PERTURB"))for(int i=0;i<d.n/8;i++){int j=d.n-1-i; if(t[i].adj[0]!=t[j].adj[0])t.swapSides(t[i].adj[0],i,t[j].adj[0],j);}' stress/main.cpp
sed -i 's/8,32,near/8,32,getenv("LOCAL")?Anchors{}:near/' stress/infer.hpp
cat > stress_test.sh <<'SH'
set -eu
bash stress/build.sh
export OMP_WAIT_POLICY=PASSIVE
for run in stable near far; do
  if [[ "$run" != stable ]]; then export PERTURB=1; fi
  if [[ "$run" == near ]]; then export LOCAL=1; else unset LOCAL; fi
  for i in 1 8; do
    ./stress/ternweave ../dev/mini/msa.fasta "$run$i.nwk" "$i" 2>"$run$i.log"
    python3 check.py "$run$i.nwk" | head -1
  done
  cmp "$run"1.nwk "$run"8.nwk
done
SH
bash stress_test.sh
```

### Partition smoke test

I used the task's two-locus protein example with a temporary directory in the writable workspace. The executable reported protein and two partitions, performed locus voting and returned `((a,b),d,c);` with the split ab | cd. This is a functional check. No reference tree was provided for this example.

```sh
cat > smoke.sh <<'SH'
set -eu
tmp=$(mktemp -d ./example.XXXXXX)
printf '>a\nMDKLWQ\n>b\nMEKLWQ\n>c\nFHNIYA\n>d\nFHNVYA\n' > "$tmp/msa.fasta"
printf 'locus\tstart\tend\np1\t1\t3\np2\t4\t6\n' > "$tmp/loci.tsv"
bash treebuild/run.sh "$tmp/msa.fasta" "$tmp/out.nwk" 1
cat "$tmp/out.nwk"
SH
bash smoke.sh
```

## Limits

- Both CPU profiles use the same executable. The program infers the alphabet from letter counts. Very short proteins rich in nucleotide letters can be ambiguous. It treats U as T in DNA, and gaps, ambiguity codes and other unrecognized characters as missing. Headers are trimmed at the ends and otherwise retained, including case. The input should have unique names and equal-length rows. Loci should be ordered, nonoverlapping and in bounds. Unlisted spans form extra partitions.
- Pairwise storage is quadratic in the taxon count. Row bounds accelerate joining but worst-case join time is cubic. The search estimates space for three directional messages per internal node plus worker scratch profiles, with a target of 16 GiB for those arrays. When necessary it subsamples columns in evenly spaced intervals with deterministic jitter for a search. This bound applies separately to the pooled search and the single-locus fits. It does not bound the whole process. Distances and the initial rate fit use all columns.
- The interface supplies no time limit argument. A soft check at 3,200 seconds skips further optional searches to leave headroom under the shortest limit. Checks occur between stages or rounds. A single long operation can still overrun a limit. The program can finish well before the available time.
- Rate grouping, single-precision profiles, branch screening, limited regraft paths, local message refreshes and a bounded number of search rounds trade exact optimization for speed. The estimate can depend on starting topology and input order, especially for identical or very incomplete sequences. The composition adjustment cannot identify all lineage-specific shifts. Local votes do not fit a full model of gene-tree discordance.
- Only the supplied mini DNA alignment had development truth. The four-sequence protein input checks the interface and partition path. No representative empirical or large protein accuracy, missing-data accuracy, discordant-gene accuracy, focal quartet score, large-panel runtime, peak memory or reference-tool comparison was measured. Larger data were unavailable and the reference comparisons are reserved for the harness. The timer measured process wall time only. I did not profile peak memory or time the separate compilation step. The development measurements do not establish a speed or accuracy win over another tool.
