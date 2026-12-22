"""
Computer correspondence statistics for the sounds in the data.
"""

import csv
import networkx as nx
import itertools
from tabulate import tabulate
import statistics


PLUS, MISSING, GAP = "+", "Ø", "-"

SITE_THRESHOLD = 5
FAMILY_THRESHOLD = 5

graph = nx.Graph()
nodes, edges = set(), set()
with open("patterns.tsv") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        patterns = row["Pattern"].split(" ")
        languages = row["Languages"].split(" ")
        glottocodes = row["Glottocodes"].split(" ")
        if int(row["Sites"]) >= SITE_THRESHOLD: # and row["Class"] == "C":
            for sound, language, glottocode in zip(
                    patterns, languages, glottocodes):
                if sound not in [PLUS, MISSING, GAP]:
                    if sound in nodes:
                        graph.nodes[sound]["families"] += [row["Family"]]
                        graph.nodes[sound]["varieties"] += [language]
                        graph.nodes[sound]["languages"] += [glottocode]
                        graph.nodes[sound]["frequency"] += 1
                    else:
                        nodes.add(sound)
                        graph.add_node(
                                sound, 
                                families=[row["Family"]],
                                varieties=[language],
                                languages=[glottocode],
                                frequency=1) 
            for (s_a, v_a, g_a), (s_b, v_b, g_b) in itertools.combinations(
                    zip(patterns, languages, glottocodes), r=2):
                if s_a not in [PLUS, MISSING, GAP] and s_b not in \
                        [PLUS, MISSING, GAP]:
                    variety_pair = "//".join(sorted([v_a, v_b]))
                    language_pair = "-".join(sorted([g_a, g_b]))

                    if (s_a, s_b) in edges:
                        graph[s_a][s_b]["families"] += [row["Family"]]
                        graph[s_a][s_b]["frequency"] += 1
                        graph[s_a][s_b]["variety_pairs"] += [variety_pair]
                        graph[s_a][s_b]["language_pairs"] += [language_pair]
                        graph[s_a][s_b]["sites"] += [row["Sites"]]
                    else:
                        graph.add_edge(
                                s_a, 
                                s_b, 
                                families=[row["Family"]], 
                                variety_pairs=[variety_pair],
                                language_pairs=[language_pair],
                                sites=[row["Sites"]], frequency=1)
                        edges.add((s_a, s_b))
                        edges.add((s_b, s_a))

source = "m"
table = []
for neighbor, scores in graph[source].items():
    families = len(set(scores["families"]))
    sites = statistics.mean([int(s) for s in scores["sites"]])
    table += [[source, neighbor, families, len(set(scores["language_pairs"])), sites, scores["frequency"]]]

print(tabulate(sorted(table, key=lambda x: x[-1], reverse=True)[:10],
               tablefmt="pipe", headers=["Source", "Target", "Families",
                                         "Language_Pairs",
                                         "Sites", "Patterns"]))


table = []
for s_a, s_b, data in graph.edges(data=True):
    families = len(set(data["families"]))
    if families >= 2:
        table += [[
            s_a, s_b, 
            families,
            len(set(data["language_pairs"])),
            len(set(data["variety_pairs"])),
            statistics.mean([int(s) for s in data["sites"]]),
            data["frequency"]]]
with open("edges.tsv", "w") as f:
    writer = csv.writer(f, delimiter="\t")
    writer.writerow([
        "Source", "Target", "Families", "Language_Pairs",
        "Variety_Pairs", "Sites", "Patterns"])
    for row in table:
        writer.writerow(row)
