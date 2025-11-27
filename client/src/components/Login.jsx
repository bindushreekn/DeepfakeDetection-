import { useState } from 'react';

export default function Login({ onLogin, onOpenSettings }) {
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');

  const submit = (e) => {
    e.preventDefault();
    // naive save — for demo only (mentor-friendly demo)
    const cred = { username, password };
    if (onLogin) onLogin(cred);
  };

  return (
    <div className="fixed inset-0 flex items-center justify-center bg-black/60 z-50">
      <div className="bg-white rounded-xl p-6 w-[420px] text-black shadow-xl">
        <h2 className="text-2xl font-bold mb-4">Sign in to Deepfake Detector</h2>
        <p className="text-sm text-gray-600 mb-4">Use any username and password for this demo — credentials are stored locally (for presentation only).</p>
        <form onSubmit={submit} className="flex flex-col gap-3">
          <input value={username} onChange={(e) => setUsername(e.target.value)} placeholder="Username" className="px-3 py-2 border rounded" required />
          <input value={password} onChange={(e) => setPassword(e.target.value)} placeholder="Password" type="password" className="px-3 py-2 border rounded" required />
          <div className="flex items-center justify-between mt-2">
            <button type="submit" className="px-4 py-2 bg-blue-600 text-white rounded">Sign in</button>
            <button type="button" onClick={onOpenSettings} className="px-4 py-2 bg-gray-200 rounded">Settings</button>
          </div>
        </form>
      </div>
    </div>
  );
}
