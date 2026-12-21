#include <iostream>
#include <vector>
#include <queue>
#include <limits>
#include <omp.h>

using namespace std;

const int INF = numeric_limits<int>::max();
using Pair = pair<int, int>;

vector<int> parallelDijkstra(int n, const vector<vector<Pair>>& graph, int start, int threads) {
	vector<int> dist(n, INF);
	dist[start] = 0;

	vector<int> currentFrontier = { start };

	while (!currentFrontier.empty()) {
		vector<vector<int>> localNext(threads);
#pragma omp parallel num_threads(threads)
		{
			int tid = omp_get_thread_num();
#pragma omp for schedule(dynamic)
			for (int i = 0; i < (int)currentFrontier.size(); i++) {
				int u = currentFrontier[i];
				for (const auto& edge : graph[u]) {
					int v = edge.first;
					int weight = edge.second;
					int newDist = dist[u] + weight;
					bool updated = false;
#pragma omp critical
					{
						if (newDist < dist[v]) {
							dist[v] = newDist;
							updated = true;
						}
					}
					if (updated) {
						localNext[tid].push_back(v);
					}
				}
			}
		}

		currentFrontier.clear();
		for (int t = 0; t < threads; t++) {
			currentFrontier.insert(
				currentFrontier.end(),
				localNext[t].begin(),
				localNext[t].end()
			);
		}
	}
	return dist;
}