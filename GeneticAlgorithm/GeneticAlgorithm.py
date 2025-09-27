import numpy as np
# Highly customizable genetic algorithm code
class GeneticAlgorithm:
    def __init__(self, **kwargs):
        self.config = kwargs  # contains operators, solution shape
        self.state_data = {
            "time_step": 0,
            "population": [],
            "eval_results": [],
            "stats": [],  # stats[i] represents the stats of the ith population's evaluation
        }
    
    def run(self, function):
        self.config["initialization"].run(self)

        while not self.config["termination"].run(self):
            self.evaluate(function)
            self.config["selection"].run(self)
            self.config["crossover"].run(self)
            self.config["mutation"].run(self)

            self.state_data["stats"].append(self.get_current_stats())  # Record the stats for this generation
            self.state_data["eval_results"] = []
            self.state_data["time_step"] += 1

    def get_current_stats(self):
        results = np.array(self.state_data["eval_results"])
        return {
            "max_fitness" : np.max(results),
            "min_fitness" : np.min(results),
            "mean_fitness" : np.mean(results),
            "std_dev" : np.std(results)
        }

    def get_description(self):
        return (
            f"GA{self.config["algorithm_id"]}\n"
            f"\tInitialization: {self.config["initialization"].description}\n",
            f"\tTermination: {self.config["termination"].description}\n",
            f"\tSelection: {self.config["selection"].description}\n",
            f"\tCrossover: {self.config["crossover"].description}\n",
            f"\tMutation: {self.config["mutation"].description}\n",
            )

    def evaluate(self, function):
        for x in self.state_data["population"]:
            self.state_data["eval_results"].append(function(x))
            self.state_data["eval_results"] = np.array(self.state_data["eval_results"])
    
    def reset_state(self):
        # Memory protection
        del self.state_data

        self.state_data = {
            "time_step": 0,
            "population": [],
            "eval_results": [],
            "stats": [],  # stats[i] represents the stats of the ith population's evaluation
        }


    