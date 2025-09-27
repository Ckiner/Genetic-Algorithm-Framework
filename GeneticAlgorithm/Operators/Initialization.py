import numpy as np
from GeneticAlgorithm.GeneticAlgorithm import GeneticAlgorithm

class RandomInitialization:
    description = "Random Initialization"
    
    def run(algorithm: GeneticAlgorithm):
        np.random.seed(algorithm.config.get('rand_seed'))
        dimensions = algorithm.config.get("dim")
        shape = (dimensions, )

        constraints = algorithm.config.get("solution_constraint")

        pop_size = algorithm.config.get("population_size")

        population = []

        for _ in range(pop_size):
            new_solution = np.random.uniform(constraints[0], constraints[1], size=shape)
            population.append(new_solution)
        
        algorithm.state_data["population"] = np.array(population)


class GridInitialization:
    description = "Grid Initialization"
    
    def run(algorithm: GeneticAlgorithm):
        dimensions = algorithm.config.get("dim")  # solutions will exist in dim-dimensional space

        constraints = algorithm.config.get("solution_constraint")

        pop_size = algorithm.config.get("population_size")

        grid_dimensions = GridInitialization.get_dimensions(dimensions, pop_size)
        population = []

        for i in grid_dimensions:
            delta = (constraints[1] - constraints[0]) / float(i)

            # evenly spaced interval among 1st dimension
            if len(population) == 0:
                population = [[delta * j + constraints[0]] for j in range(int(i))]
                continue
            
            
            for j in range(int(i)):
                # Expand existing solutions to next dimension
                if j == 0:
                    for p in population:
                        p.append(constraints[0])
                else:
                    new_solutions = []
                    depth = delta * j + constraints[0]

                    for k in range(len(population)):
                        if len(new_solutions) + len(population) == pop_size:
                            break

                        p = population[k]
                        new_p = p.copy()
                        new_p[-1] = depth
                        new_solutions.append(new_p)
                    
                    population.extend(new_solutions)
        
        algorithm.state_data["population"] = np.array(
            np.array(arr) for arr in population
        )
                    

    
    def get_dimensions(dimensions, pop_size) -> iter:
        # Calculate volume of rectangular prism in dim-dimensional space needed to fit population
        nth_root = np.ceil(np.power(pop_size, 1/float(dimensions)))
        grid_dimensions = np.array([nth_root for _ in range(dimensions)])
        grid_volume = np.power(nth_root, float(dimensions))  # >= pop_size
        
        # Gradually shrink prism until it is the smallest prism that fits population
        idx = 0
        while grid_volume >= pop_size:
            grid_volume /= grid_dimensions[idx]
            grid_dimensions[idx] -= 1
            grid_volume *= grid_dimensions[idx]
            idx = (idx + 1) % int(dimensions)

        # Add 1 to the last decreased index
        idx = (int(dimensions) + idx - 1) % int(dimensions)
        grid_dimensions[idx] += 1

        return grid_dimensions




        
            
            

