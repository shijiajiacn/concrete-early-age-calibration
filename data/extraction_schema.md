# Extraction instructions for D, only after STATUS_D1

Apply PREREG_v11_2.md. Use UTF-8 CSV named extract_<team>.csv with exactly these columns. One paired row per mix.

doi,date,first_author,title,journal,url,table,page,mix_id,cement,slag,fly_ash,silica_fume,calcined_clay,limestone_powder,water,superplasticizer,coarse_aggregate,fine_aggregate,other_binder,age7,y7,age28,y28,notes

Lowercase DOI, ISO date, citable author string, full title, venue, source URL, mixture and strength table numbers (both), printed page(s) or numbered section for unpaginated web, mixture label, all masses in kg/m³, MPa, notes on any derived quantities, binder and aggregate replacements, admixtures and evidence of completeness. Exclude unresolved names, units and compositions. Include 0 for absent constituents only where a complete recipe supports this. Convert reproducible ratios with arithmetic documented. Include only unique rounded keys. At least 6 paired mixes per DOI. Aim for at least 7 qualifying studies per team. Avoid wasting effort on tables reporting just graphics, or insufficient paired rows.

Log all screened candidates in screen_<team>.csv with header doi,url,decision,reason. Keep a record of separate re-reading of each table in qc_<team>.md. Keep evidence supporting numeric entries available for independent rechecking (URL, concise script/notes and copied relevant tables if open license) under your own folder. Do not run any predictions. 

