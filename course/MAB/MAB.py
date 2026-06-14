import numpy as np
import matplotlib.pyplot as plt

class BernoulliBandit:
    def __init__(self, K):
        self.probs = np.random.uniform(size=K)
        self.K = K
        self.best_idx = np.argmax(self.probs)
        self.best_prob = self.probs[self.best_idx]

    def step(self, k):
        if np.random.rand() < self.probs[k]:
            return 1
        else:
            return 0
        
class Solver:
    def __init__(self, bandit):
        self.bandit = bandit
        self.regret = 0
        self.counts = np.zeros(self.bandit.K)
        self.actions = []
        self.regrets = []

    def update_regret(self, k):
        self.regret += self.bandit.best_prob - self.bandit.probs[k]
        self.regrets.append(self.regret)

    def run_one_step(self):
        raise NotImplementedError
    
    def run(self, num_steps):
        for _ in range(num_steps):
            k = self.run_one_step()
            self.counts[k] += 1
            self.update_regret(k)
            self.actions.append(k)

class EpsilonGreedy(Solver):
    def __init__(self, bandit, epsilon = 0.01, init_prob = 1.0):
        super(EpsilonGreedy, self).__init__(bandit)
        self.epsilon = epsilon
        self.estimates = np.array([init_prob] * self.bandit.K)

    def run_one_step(self):
        if np.random.random() < self.epsilon:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)
        r = self.bandit.step(k)
        self.estimates[k] += 1 / self.counts[k] * (r - self.estimates[k])
        return k
    
class DecayingEpsilonGreedy(EpsilonGreedy):
    def __init__(self, bandit, epsilon = 1.0, init_prob = 1.0):
        super(DecayingEpsilonGreedy, self).__init__(bandit, epsilon, init_prob)
        self.step_num = 0

    def run_one_step(self):
        self.step_num += 1
        if np.random.random() < self.epsilon / self.step_num:
            k = np.random.randint(0, self.bandit.K)
        else:
            k = np.argmax(self.estimates)
        r = self.bandit.step(k)
        self.estimates[k] += 1 / (self.counts[k] + 1) * (r - self.estimates[k])
        return k

    
def plot_results(solvers, solver_names):
    for idx, solver in enumerate(solvers):
        time_list = range(len(solver.regrets))
        plt.plot(time_list, solver.regrets, label=solver_names[idx])
    plt.xlabel('Time steps')
    plt.ylabel('Cumulative regrets')
    plt.title('%d-armed bandit' % solvers[0].bandit.K)
    plt.legend()
    plt.show()

np.random.seed(1)
K = 10
bandit_10_arm = BernoulliBandit(K)
epsilon_greedy_solver = DecayingEpsilonGreedy(bandit_10_arm, epsilon=10.0)
epsilon_greedy_solver.run(5000)
print('epsilon-贪婪算法的累积懊悔为：', epsilon_greedy_solver.regret)
plot_results([epsilon_greedy_solver], ["EpsilonGreedy"])