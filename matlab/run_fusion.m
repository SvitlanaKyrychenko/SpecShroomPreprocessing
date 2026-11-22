function run_fusion(in_file, out_file, move_factor)
% Step 4 of preprocess.py: logistic splicing correction of one registered capture pair.
%
% in_file  : .mat written by preprocess.py with capture_1 (rows x cols x V), wvl_1 (V x 1),
%            capture_2 (rows x cols x S), wvl_2 (S x 1), all double; capture 1 has the shorter wavelengths
% out_file : .mat with full_cube (rows x cols x F) and wvl_full (F x 1)
% move_factor : 0..1; 0 = only capture 1 is rescaled, 1 = only capture 2, 0.5 = both to their mean
%
% Uses HS_splice from https://github.com/federigr/HyperspectralSplicingCorrection
% (git submodule, Grillini et al. 2023). Needs the Curve Fitting Toolbox.

addpath(fullfile(fileparts(mfilename('fullpath')), 'HyperspectralSplicingCorrection'));
data = load(in_file);
[full_cube, wvl_full] = HS_splice(data.capture_1, data.wvl_1(:), data.capture_2, data.wvl_2(:), move_factor);
save(out_file, 'full_cube', 'wvl_full', '-v7');
end
