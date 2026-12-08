inputDir = '/MATLAB Drive/smallgraphs/symmetrized/';
outputDir = fullfile(inputDir, 'normalized');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

files = dir(fullfile(inputDir, '*.mat'));

for k = 1:numel(files)
    inputPath = fullfile(inputDir, files(k).name);
    data = load(inputPath);

    % Validate the matrix (each one)
    assert(isfield(data, 'fibergraph'), ...
        'Missing fibergraph: %s', files(k).name);

    A = data.fibergraph;

    assert(isnumeric(A) && isreal(A) && isequal(size(A), [70, 70]), ...
        'Expected a real 70x70 matrix: %s', files(k).name);

    assert(all(isfinite(A(:))) && all(A(:) >= 0), ...
        'Invalid matrix values: %s', files(k).name);

    assert(issymmetric(A), ...
        'Matrix is not symmetric: %s', files(k).name);

    A = double(A);

    % Calculate total connectivity for each region
    % (need the sum to normalize it)
    rowTotals = full(sum(A, 2));

   % Avoid division by zero for isolated regions
    denominator = rowTotals;
    denominator(denominator == 0) = 1;

    %Normalize each row by its total connectivity
    W = spdiags(1 ./ denominator, 0, 70, 70) * A;

    % Scale the largest weight to  1
    maxWeight = full(max(W(:)));

    if maxWeight > 0
        W = W / maxWeight;
    end

    % Verifying normalized values
    assert(all(isfinite(W(:))) && ...
        all(W(:) >= 0) && all(W(:) <= 1), ...
        'Normalization failed: %s', files(k).name);

    if any(rowTotals == 0)
        warning('%s has %d isolated regions.', ...
            files(k).name, sum(rowTotals == 0));
    end

    %Save each output normalized matrix under the original name
    data.fibergraph = W;
    outputPath = fullfile(outputDir, files(k).name);
    save(outputPath, '-struct', 'data');
end

fprintf('Normalized %d matrices.\n', numel(files));