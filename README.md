All computations were performed using Orca 6.1.1 on the Sapelo2 HPC at the University of Georgia. The workflow and equations used herein are derived from the chemical shift approach described by Plazinski and Widmalm.
Conformer searches were conducted using GOAT5 at xTB2 level with ALPB solvation with MAXEN set to 12.0 kcal mol-1 to ensure all relevant conformers were found.
DFT optimizations were performed at the ωB97X-D4/6-31+G(d,p) level with tight convergence and implicit water solvation using the CPCM model.
Chemical shielding calculations were conducted using the GIAO method at the ωB97X-D4/6-31+G(d,p) level of theory with implicit water solvation using the CPCM model.
A series of Python scripts were developed with Claude Opus 5 to automate compound selection and calculations. A summary of the workflow can be found below.

Computational workflow.
Operation	Function	Output
1.	extract_chairs.py	Extracts 4C1 conformers and labels them by side chain conformation. 	Conformer .xyz files extracted into /selected
-	classify_ensemble.py	Imported by extract_chairs. Measures N5-C5-C6-06 and C4-C5-C6-O6 torsions and assigns a rotamer (gg, gt, or tg). Assigns pucker based on Cremer-Pople	-
2.	make_inputs.sh	Reads .xyz files from /selected and generates input files for geometry optimization.	Input files into wb_inp
3.	Slurm Job Array	Run an array of geometry optimization and frequency calculations. User must create output folder.	Optimized structures into designated output, i.e run_wb.
4.	check_run.py	Checks the DFT optimization for failed jobs. Can also check NMR ouputs.	Prints any failed jobs.
5.	analyze_conformers.py	Analyzes the structures generated from DFT optimization and reclassifies their sidechain conformation.
Removes duplicate structures. Computes Boltzmann populations from Gibbs free energies at 298.15 K (eq 1).	Populations.csv
6.	basin_trim.py	Selects the minimum number of the lowest energy structures to reach ~95% by Boltzmann weight	Populations_trim.csv
7.	make_nmr_inputs.py	Reads the populations_trim.csv and extracts the xyz coordinates from the identified structures. Generates GIAO input files for each structure. 	Input files into nmr_inp.
8.	Slurm Job Array	Run an array of GIAO shielding calculations.
User must create output folder.	Calculated GIAO shielding into designated output, i.e run_nmr
9.	fit_shift_populations.py	Calculations the final populations by comparison with experimental chemical shifts, according to the equations 2-7. Requires an experimental chemical shift txt.	Shift_fit_*.csv

