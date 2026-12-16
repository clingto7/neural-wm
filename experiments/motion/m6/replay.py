"""Simulate every predetermined candidate. No candidate selection or scoring here."""
from worlds import np,sys,Path,HELD
from teach import mix,simulate


def replay(out):
    data = np.load(out/'test-features.npz')
    p,c = data['p'],data['c']
    bank = np.stack([p,c[:,0],c[:,1],c[:,2],mix(p,c[:,2],.5,.5)],axis=0)
    for i,action in enumerate(HELD):
        q = simulate(bank.reshape(-1,12),action)
        np.save(out/f'replay{i}.npy',q.reshape(*bank.shape[:2],31,7))
        print(i,action,flush=True)


if __name__=='__main__':
    replay(Path(sys.argv[1]))
