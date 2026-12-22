import pathlib
from lingpy import Wordlist, Alignments
from lingpy.sequence.sound_classes import prosodic_string
from lingrex.copar import CoPaR
from lingrex.trimming import Sites
from lingrex.util import add_structure
import random
import collections
import csv


def sample_data(wl, num_taxa=8, max_samples=200):
    samples = set()
    if wl.width >= num_taxa:
        for i in range(max_samples):
            samples.add(tuple(sorted(random.sample(wl.cols, k=num_taxa))))
    wordlists = []
    for sample in samples:
        wordlist_ = {0: [c for c in wl.columns]}
        for idx, doculect in wl.iter_rows("doculect"):
            if doculect in sample:
                wordlist_[idx] = [cell for cell in wl[idx]]
        yield wordlist_


def pattern_counts(cop, sites, missing="Ø", verbose=False):
    patterns = []
    for (cogid, pos) in sites:

        patterns += [cop.sites[cogid, pos][1]]


    scores = []
    for i in range(len(patterns[0])):
        col = []
        for row in patterns:
            col += row[i]
        scores += [len([c for c in col if c != missing])]
    if verbose:
        for p in patterns:
            print("\t".join(p))
        print("\t".join([str(s) for s in scores]))
        input()
    return scores
        


MIN_SITES = 3
MISSING = "Ø"
PLUS = "+"
GAP = "-"
NUM_TAXA = 6
MAX_SAMPLES = 100

patterns = []
reflexes = {}


pidx = 1
for ds in list(pathlib.Path("lexibench").glob("lingpy_wordlists/*-*.tsv")):
    print(f"[i] analyzing {ds.name}...")
    wl = Wordlist(str(ds))
    # add column with structural information on cv for segments
    wl.add_entries("original_tokens", "tokens", lambda x: x)
    for idx, tokens in wl.iter_rows("tokens"):
        wl[idx, "tokens"] = [t.split("/")[1] if "/" in t else t for t in tokens]
    
    # get the family
    family = wl[list(wl)[0], "family"]
    for wl_ in sample_data(wl, num_taxa=NUM_TAXA, max_samples=MAX_SAMPLES):

        # the alignments are carried out in a problematic way that should be 
        # ideally modified later, since we overwrite the content of wl_, but 
        # we must add the information about the header later in wl_[0]
        alms = Alignments(wl_, ref="cogid", transcription="form")
        alms.align(method="library")

        # carry out trimming now
        for cogid, msa in alms.msa["cogid"].items():
            trimmed = Sites(msa["alignment"]).trimmed().to_alignment()
            for idx, alm in zip(msa["ID"], trimmed):
                alms[idx, "alignment"] = alm 
                alms[idx, "tokens"] = [t for t in alm if t != GAP]
                
        # now add new tokens
        conv = {}
        blacklist = []
        for idx, tokens in alms.iter_rows('tokens'):
            try:
                conv[idx] = " ".join(prosodic_string(tokens, _output="CcV"
                                                 ).replace("_", "+"))
            except ValueError:
                blacklist += [idx]
                print("[!] excluding ", idx, " ".join(tokens))
        alms.add_entries("structure", conv, lambda x: x)

        # get languages and glottocodes
        language_lookup = dict([(b, c) for _, b, c in
                                alms.iter_rows("doculect", "glottolog")])
        languages = alms.cols
        glottocodes = [language_lookup[lng] for lng in languages]

        # convert to dictionary internally
        alm_dict = {0: alms.columns}
        for idx in alms:
            if idx not in blacklist:
                alm_dict[idx] = alms[idx]

        print("... sampling patterns")
        cop = CoPaR(
                alm_dict, 
                transcription="form", 
                ref="cogid", 
                structure="structure"
                )
        cop.get_sites()
        cop.cluster_sites()
        sampled = 0
        for (pos, pattern), sites in cop.clusters.items():
            if pos in "CcVv" and len(sites) >= MIN_SITES and min(
                    pattern_counts(cop, sites)) >= 2:
                sounds = [sound for sound in pattern if sound not in \
                        (MISSING, PLUS, GAP)]
                if len(sounds) > 1 and not MISSING in pattern:
                    patterns.append([
                        pidx,
                        family,
                        pos,
                        len(sites),
                        " ".join(sorted([sound for sound in pattern if \
                                sound not in (MISSING, PLUS, GAP)])),
                        " ".join(pattern),
                        " ".join(languages),
                        " ".join(glottocodes)
                        ])
                    sampled += 1

                    # write sites to our lookup for alignments
                    for cogid, pos in sites:
                        reflexes[pidx, cogid, pos] = []
                        for lng, alm, idx in zip(
                                cop.msa["cogid"][cogid]["taxa"], 
                                cop.msa["cogid"][cogid]["alignment"],
                                cop.msa["cogid"][cogid]["ID"]):
                            reflexes[pidx, cogid, pos].append([
                                pidx,
                                lng,
                                language_lookup[lng],
                                family,
                                cogid,
                                pos,
                                alm[pos],
                                " ".join(alm),
                                " ".join(cop[idx, "original_tokens"]),
                                ds.name])

                    pidx += 1
        print(f"... sampled {sampled} patterns.")

with open("patterns.tsv", "w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["ID", "Family", "Class", "Sites", "Sounds", "Pattern", 
                     "Languages", "Glottocodes"])
    for row in patterns:
        writer.writerow(row)
print("[i] wrote patterns to file.")

with open('reflexes.tsv', 'w') as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow(["Pattern_ID", "Variety", "Glottocode", "Family",
                     "Cognateset", "Position", "Sound", "Alignment", 
                     "Tokens",
                     "Dataset"])
    for pid, refs in reflexes.items():
        for row in refs:
            writer.writerow(row)
