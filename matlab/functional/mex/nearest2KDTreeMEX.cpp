// [partner, nearest, second] = nearest2KDTreeMEX(A, B)
//
// Two nearest rows of B for each row of A (N-by-D single), squared distances. Row numbers start
// at 1; second is Inf if B has only one row.
//
// Best-bin-first search of one k-d tree, as in Lowe, "Distinctive Image Features from
// Scale-Invariant Keypoints" (IJCV 2004): the most promising buckets are visited first, and the
// search stops after 200 rows. It is fast but can miss a neighbor. An exact search of the tree has
// to visit nearly all rows of long descriptors. The C++ version of the program does the same
// (cpp/src/matching/kd_tree.cpp).
//
// Compile: mex -O nearest2KDTreeMEX.cpp

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <numeric>
#include <vector>

#include "mex.h"

namespace {

struct Neighbors {
    int partner;
    float nearest;
    float second;
};

class KdTree {
public:
    // points: one row after the other
    KdTree(const std::vector<float>& points, std::size_t length)
        : length_(length), order_(points.size() / length) {
        std::iota(order_.begin(), order_.end(), 0);
        build(points, 0, static_cast<int>(order_.size()));
    }

    Neighbors search(const float* query) {
        const float infinity = std::numeric_limits<float>::infinity();
        const auto isFarther = [](const Branch& a, const Branch& b) { return a.bound > b.bound; };
        Neighbors best = {0, infinity, infinity};
        open_.assign(1, Branch{0, 0});

        for (int checks = 0; checks < maxChecks && !open_.empty();) {
            const Branch next = open_.front();
            std::pop_heap(open_.begin(), open_.end(), isFarther);
            open_.pop_back();
            if (next.bound >= best.second) break; // the others are even farther away

            const Node* node = &nodes_[next.node];
            while (node->dimension >= 0) {
                const float offset = query[node->dimension] - node->split;
                const float bound = next.bound + offset * offset;
                if (bound < best.second) {
                    open_.push_back(Branch{bound, offset < 0 ? node->right : node->left});
                    std::push_heap(open_.begin(), open_.end(), isFarther);
                }
                node = &nodes_[offset < 0 ? node->left : node->right];
            }

            compare(*node, query, best);
            checks += node->count;
        }
        return best;
    }

private:
    static constexpr int bucketSize = 8;
    static constexpr int maxChecks = 200;

    struct Node {
        int first;     // range of order_
        int count;
        int dimension; // -1: bucket
        float split;
        int left;      // node, or number of the bucket
        int right;
    };

    struct Branch { // side of a node that was not visited yet
        float bound;
        int node;
    };

    int widestDimension(const std::vector<float>& points, int first, int last) const {
        // The largest variance of up to 100 rows
        const int samples = std::min(last - first, 100);
        const int step = (last - first) / samples;
        std::vector<float> sum(length_), squares(length_);
        for (int k = 0; k < samples; ++k) {
            const float* point = points.data() + order_[first + k * step] * length_;
            for (std::size_t d = 0; d < length_; ++d) {
                sum[d] += point[d];
                squares[d] += point[d] * point[d];
            }
        }
        for (std::size_t d = 0; d < length_; ++d) squares[d] -= sum[d] * sum[d] / static_cast<float>(samples);
        return static_cast<int>(std::max_element(squares.begin(), squares.end()) - squares.begin());
    }

    int build(const std::vector<float>& points, int first, int last) {
        const std::size_t number = nodes_.size();
        nodes_.push_back(Node{first, last - first, -1, 0, -1, -1});

        if (last - first <= bucketSize) {
            const std::size_t at = buckets_.size();
            nodes_[number].left = static_cast<int>(at / (bucketSize * length_));
            buckets_.resize(at + bucketSize * length_, 1e10F); // empty places are far away
            for (int k = first; k < last; ++k)
                for (std::size_t d = 0; d < length_; ++d)
                    buckets_[at + d * bucketSize + (k - first)] = points[order_[k] * length_ + d];
            return static_cast<int>(number);
        }

        // Split at the median
        const int dimension = widestDimension(points, first, last);
        const auto value = [&](std::size_t row) { return points[row * length_ + dimension]; };
        const int middle = first + (last - first) / 2;
        std::nth_element(order_.begin() + first, order_.begin() + middle, order_.begin() + last,
                         [&](std::size_t a, std::size_t b) { return value(a) < value(b); });
        const float split = value(order_[middle]);
        const int left = build(points, first, middle);
        const int right = build(points, middle, last);
        nodes_[number] = Node{first, last - first, dimension, split, left, right};
        return static_cast<int>(number);
    }

    void compare(const Node& bucket, const float* query, Neighbors& best) const {
        // One dimension after the other, so that the compiler compares all rows at once
        float distance[bucketSize] = {};
        const float* rows = buckets_.data() + bucket.left * bucketSize * length_;
        for (std::size_t d = 0; d < length_; ++d, rows += bucketSize)
            for (int k = 0; k < bucketSize; ++k) {
                const float difference = query[d] - rows[k];
                distance[k] += difference * difference;
            }

        for (int k = 0; k < bucket.count; ++k) {
            if (distance[k] < best.nearest) {
                best = Neighbors{static_cast<int>(order_[bucket.first + k]), distance[k], best.nearest};
            } else if (distance[k] < best.second) {
                best.second = distance[k];
            }
        }
    }

    std::size_t length_;
    std::vector<std::size_t> order_;
    std::vector<Node> nodes_;
    std::vector<float> buckets_; // bucketSize rows each, the numbers of one dimension together
    std::vector<Branch> open_;
};

// MATLAB stores one column after the other
std::vector<float> rowsOf(const mxArray* matrix) {
    const std::size_t rows = mxGetM(matrix), length = mxGetN(matrix);
    const float* from = static_cast<const float*>(mxGetData(matrix));
    std::vector<float> result(rows * length);
    for (std::size_t d = 0; d < length; ++d)
        for (std::size_t k = 0; k < rows; ++k) result[k * length + d] = from[d * rows + k];
    return result;
}

void findNeighbors(const mxArray* A, const mxArray* B, std::uint32_t* partner, float* nearest, float* second) {
    const std::size_t length = mxGetN(A);
    const std::vector<float> queries = rowsOf(A);
    KdTree tree(rowsOf(B), length);
    for (std::size_t k = 0; k < mxGetM(A); ++k) {
        const Neighbors found = tree.search(queries.data() + k * length);
        partner[k] = static_cast<std::uint32_t>(found.partner + 1);
        nearest[k] = found.nearest;
        second[k] = found.second;
    }
}

} // namespace

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[]) {
    if (nrhs != 2 || nlhs > 3) mexErrMsgIdAndTxt("nearest2KDTreeMEX:Arguments", "Use [partner, nearest, second] = nearest2KDTreeMEX(A, B).");
    for (int k = 0; k < 2; ++k)
        if (!mxIsSingle(prhs[k]) || mxIsComplex(prhs[k]) || mxIsSparse(prhs[k]) || mxGetNumberOfDimensions(prhs[k]) != 2)
            mexErrMsgIdAndTxt("nearest2KDTreeMEX:Type", "A and B must be real matrices of class single.");
    if (mxGetN(prhs[0]) != mxGetN(prhs[1]) || mxGetN(prhs[0]) == 0 || mxGetM(prhs[1]) == 0)
        mexErrMsgIdAndTxt("nearest2KDTreeMEX:Size", "A and B need the same number of columns, and B at least one row.");

    mxArray* results[3];
    results[0] = mxCreateNumericMatrix(mxGetM(prhs[0]), 1, mxUINT32_CLASS, mxREAL);
    results[1] = mxCreateNumericMatrix(mxGetM(prhs[0]), 1, mxSINGLE_CLASS, mxREAL);
    results[2] = mxCreateNumericMatrix(mxGetM(prhs[0]), 1, mxSINGLE_CLASS, mxREAL);
    bool isOutOfMemory = false;
    try {
        findNeighbors(prhs[0], prhs[1], static_cast<std::uint32_t*>(mxGetData(results[0])),
                      static_cast<float*>(mxGetData(results[1])), static_cast<float*>(mxGetData(results[2])));
    } catch (const std::bad_alloc&) {
        isOutOfMemory = true;
    }
    if (isOutOfMemory) mexErrMsgIdAndTxt("nearest2KDTreeMEX:Memory", "Not enough memory.");
    for (int k = 0; k < std::max(nlhs, 1); ++k) plhs[k] = results[k];
}
