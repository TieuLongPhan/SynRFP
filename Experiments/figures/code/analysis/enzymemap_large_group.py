from collections import Counter
from enzymemap_cohort import read_candidates, assign_groups
c,_ = read_candidates('enzymemap_v2_brenda2023.csv.gz', 12)
rows = assign_groups(c)
test = [r for r in rows if r['split']=='test']
n = Counter(r['group_id'] for r in test)
print('test rows', len(test), 'groups', len(n), n.most_common(3))
g, size = n.most_common(1)[0]
big = [r for r in rows if r['group_id']==g]
keys = Counter(k for r in big for k in r['scaffold_keys'])
print('scaffold keys', len(keys), 'acyclic keys', sum(k.startswith('acyclic') for k in keys))
print('rows with any acyclic key', sum(any(k.startswith('acyclic') for k in r['scaffold_keys']) for r in big)/len(big))
print('rows with two or more keys', sum(len(r['scaffold_keys'])>1 for r in big))
print(keys.most_common(12))
print(Counter(r['ec2'].split('.')[0] for r in big).most_common())
