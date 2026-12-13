/* Shared verbatim by the hosted replica and attacker: visitor UA, never server OS. */
window.chooseFontProfile = function(requested) {
  requested = requested || 'auto';
  if (requested === 'times' || requested === 'liberation') return requested;
  if (requested !== 'auto') throw Error('Unknown font/model profile');
  const declared = navigator.userAgentData && navigator.userAgentData.platform;
  const agent = navigator.userAgent || '';
  if (declared === 'Windows' || (!declared && /Windows|Win32|Win64/i.test(agent))) return 'times';
  if (declared === 'Linux' || (!declared && /Linux/i.test(agent) && !/Android/i.test(agent))) return 'liberation';
  throw Error('Auto selection supports Windows and Linux desktop browsers; choose an explicit supported profile');
};
