import json
from pathlib import Path
import pytest
from src.onsite_common.routes import parse_route_xml, inventory, assign_311, assignment_order

def xml(tmp_path):
 lines=['<routes>']
 for f in range(44):
  for r in range(5): lines.append(f'<route id="F{f:02d}_R{r}" town="Town{f%5}" scenario_family="Family{f:02d}"/>')
 lines.append('</routes>'); p=tmp_path/'routes.xml'; p.write_text('\n'.join(lines)); return p

def test_inventory_220_44x5(tmp_path):
 inv=inventory(parse_route_xml(xml(tmp_path))); assert inv['total_routes']==220; assert inv['family_count']==44; assert set(inv['family_route_counts'].values())=={5}

def test_split_is_311_and_stable(tmp_path):
 routes=parse_route_xml(xml(tmp_path)); fam=[r.route_id for r in routes if r.scenario_family=='Family00']
 a=assign_311(fam,'Family00',7); b=assign_311(list(reversed(fam)),'Family00',7)
 assert a==b; assert [x['split'] for x in a].count('train_seed')==3; assert [x['split'] for x in a].count('iterative_validation')==1; assert [x['split'] for x in a].count('frozen_holdout')==1
 assert assignment_order(fam,'Family00',7)==assignment_order(fam,'Family00',7)

def test_parser_rejects_duplicate(tmp_path):
 p=tmp_path/'bad.xml'; p.write_text('<routes><route id="x" town="T" scenario_family="F"/><route id="x" town="T" scenario_family="F"/></routes>')
 with pytest.raises(ValueError): parse_route_xml(p)
