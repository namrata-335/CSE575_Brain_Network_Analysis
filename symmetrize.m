inputDir = "/MATLAB Drive/smallgraphs/";
outputDir = fullfile(inputDir, 'symmetrized');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

files = dir(fullfile(inputDir, '*.mat'));

for k = 1:numel(files)
    inputPath = fullfile(inputDir, files(k).name);
    data = load(inputPath);

    assert(isfield(data, 'fibergraph'), ...
        'Missing fibergraph: %s', files(k).name);

    A = data.fibergraph;

    assert(isequal(size(A), [70, 70]), ...
        'Unexpected matrix dimensions: %s', files(k).name);

    assert(all(isfinite(A(:))) && all(A(:) >= 0), ...
        'Invalid matrix values: %s', files(k).name);

    assert(nnz(tril(A)) == 0, ...
        'Matrix is not strictly upper triangular: %s', files(k).name);

    data.fibergraph = A + A.';

    outputPath = fullfile(outputDir, files(k).name);
    save(outputPath, '-struct', 'data');
end