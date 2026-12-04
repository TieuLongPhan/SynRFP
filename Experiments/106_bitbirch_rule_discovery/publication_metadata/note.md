# Request 106 BitBIRCH coherence and class recovery

BitBIRCH replay matched 4,680 of 4,680 released endpoint hashes. The maximum absolute AMI difference was 1.736e-09. The corresponding k-means difference was 1.577e-11 over 840 released endpoint scores. K-means uses the saved Study 61 assignments underlying the Study 65 row-count release with the original 10 initialization seeds.

The 4,500 BitBIRCH partitions cover ten populations, six fingerprints, five orders and 15 thresholds. ECReact L1–L3 and SynTemp R0–R2 each have identical source rows in identical order within their family. The three labels in each family reuse its clustering. There are 6,300 BitBIRCH and 980 k-means endpoint partitions, each evaluated at nine size and purity combinations. cRXNFP uses its native embedding for k-means. Its BitBIRCH binarization remains excluded under Request 91.

Clusters need at least m encoded records and a majority class share of at least t. The purity denominator includes every assigned record, including refusal placeholders. Coverage counts encoded records in coherent clusters over all source records. Eligible classes have at least m source records. The small-class split uses strictly below the median of all class sizes. Missing recovery shares indicate an empty eligible class group. Each null uses 20 fixed label shuffles across the full endpoint with cluster assignments and refusal masks held fixed. The reported null SD uses the sample standard deviation.

**The primary rule passes.** Default SynRFP mean coverage was 27.3773%, with 0.0002% under permutation and a 27.3771% excess. Default mean class recovery was 65.3294%. The primary comparison uses ten equally weighted blocks after averaging the three ECReact levels. SynTemp R1 and R2 are secondary.

| Comparator | Coverage difference | Holm p | Recovery difference |
|---|---:|---:|---:|
| drfp | +19.5612% | 0.00977 | +32.9323% |
| rdkit_struct | +27.3773% | 0.00781 | +65.3294% |
| rdkit_diff | +18.7071% | 0.00781 | +9.5839% |
| rxnfp_mlm | +27.3773% | 0.00781 | +65.3294% |

The other decision rows are descriptive. Closest-to-k thresholds use mean cluster counts and break ties at the lower threshold, computed separately for 0.20–0.80 and 0.10–0.80.

Saved example selections contain 16 clusters. Clusters are ordered by size with earliest source position breaking ties. Each export lists the first ten source rows and up to five top class shares.

BitBIRCH replay used 19.8 wall minutes. BitBIRCH scoring used 0.7 minutes, and archived k-means scoring used 2.4 minutes. Runs used the CPU on AMD Ryzen Threadripper 7970X 32-Cores with 64 logical CPUs and a 24-worker fit pool.
